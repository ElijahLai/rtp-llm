"""Train-free MoE expert pruning for GLM-5.x on rtp-llm (in-tree, no overlay).

This module is compiled into the rtp_llm wheel (it lives under a directory that
`//rtp_llm/models_py:models` already globs, `model_desc/*.py`). It is called
once from `DeepSeekV2._create_python_model` right after `self.py_model` is
built, via `maybe_install_glm_prune(self.py_model, ckpt_path=...)`.

It is fully self-contained: no vLLM/transformers deps, and the per-layer
predictor definition (`NormPredictor`) matches the trained checkpoints shipped
inside the model directory at `<ckpt_path>/predictors/norm_predictor_layer_{i}.pt`.

Mechanism (per MoE layer). rtp-llm's Python MoE path (GenericMoeLayer,
generic_moe.py) finalizes the router's original top-8 (indices + weights,
already renormalized + routed_scaling_factor applied) and then calls
    self.fused_moe(hidden_states=, topk_weights=, topk_ids=, ...)
just before the expert GEMMs. We wrap that `fused_moe.forward` so that, for the
chosen 8 experts, we:
  - predict each expert's output L2 norm with a frozen per-layer NormPredictor
  - score = routing_weight * predicted_norm      (over the chosen 8)
  - keep top-K by score and COMPACT the routing tensors to [T, K]
  - NO renorm  (kept weights are the router's originals)

Compute-saving: dropping the (8-K) lowest-scored slots by compacting [T,8] ->
[T,K] means the dropped experts never enter moe_align_block_size, so their
expert GEMM is never launched -> ~(8-K)/8 of the MoE expert FLOPs are saved.
The numerical output is identical to zeroing the dropped weights. K is a fixed
constant so the shape stays static -> CUDA graphs are safe. Executors read
top_k dynamically from topk_ids.size(1), so compacting needs no other change.

Configuration (self-contained in the model, overridable by env):
  keep_k    experts kept out of top-8.
            env GLM_PRUNE_KEEP_K  >  <ckpt_path>/config.json:"glm_prune_keep_k"
            >  DEFAULT_TOP_K (8 == pruning OFF)
  pred_dir  directory with norm_predictor_layer_{i}.pt
            env GLM_PRUNE_PRED_DIR  >  <ckpt_path>/predictors
  dtype     predictor compute dtype, env GLM_PRUNE_PRED_DTYPE = bf16 (default) | fp32

Disabled (keep_k >= 8) => zero-cost no-op, so other models sharing the
DeepSeekV2 path are unaffected.
"""

import json
import os

import torch
import torch.nn as nn

DEFAULT_TOP_K = 8  # GLM-5.x router top-k

# Precision of the predictor path (weights + input + scoring). Default bf16:
# the predictor is a tiny MLP whose only job is to RANK experts, so bf16 is
# enough and matches the model's bf16 activations (no fp32 up-cast).
_PRED_DTYPE_MAP = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}
PRED_DTYPE = _PRED_DTYPE_MAP[os.environ.get("GLM_PRUNE_PRED_DTYPE", "bf16").lower()]

_PRUNE_LOGGED = False


class NormPredictor(nn.Module):
    """Predicts the L2 norm of every expert's output from a MoE layer input.

    Structure MUST match the trained checkpoints in
    <ckpt_path>/predictors/norm_predictor_layer_{i}.pt.
    """

    def __init__(self, hidden_size=6144, num_experts=256, bottleneck=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, num_experts),
        )

    def forward(self, x):
        return self.net(x)


class _PredictorHolder:
    """Lazily loads a per-layer NormPredictor onto the device of the first call."""

    def __init__(self, layer_idx: int, pred_dir: str):
        self.layer_idx = layer_idx
        self.pred_dir = pred_dir
        self._pred = None

    def get(self, device: torch.device) -> NormPredictor:
        if self._pred is None:
            path = os.path.join(
                self.pred_dir, f"norm_predictor_layer_{self.layer_idx}.pt"
            )
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"[glm_prune] missing predictor for layer {self.layer_idx}: {path}"
                )
            sd = torch.load(path, map_location="cpu", weights_only=True)
            pred = NormPredictor()
            pred.load_state_dict(sd)
            self._pred = (
                pred.to(device=device, dtype=PRED_DTYPE).eval().requires_grad_(False)
            )
        return self._pred


def _make_pruned_fused_moe_forward(orig_forward, holder: _PredictorHolder,
                                   keep_k: int, top_k: int):
    def pruned_forward(*args, **kwargs):
        global _PRUNE_LOGGED
        hidden_states = kwargs.get("hidden_states")
        topk_weights = kwargs.get("topk_weights")
        topk_ids = kwargs.get("topk_ids")
        # Unexpected call convention -> do not prune, forward untouched.
        if hidden_states is None or topk_weights is None or topk_ids is None:
            return orig_forward(*args, **kwargs)

        if not _PRUNE_LOGGED:
            _PRUNE_LOGGED = True
            print(
                f"[glm_prune] pruning path LIVE (keep_k={keep_k}, top_k={top_k}) "
                f"layer={holder.layer_idx}",
                flush=True,
            )

        if keep_k < top_k:
            pred = holder.get(hidden_states.device)
            with torch.no_grad():
                norms = pred(hidden_states.to(PRED_DTYPE))     # [T, 256]
                sel = norms.gather(1, topk_ids.long())         # [T, top_k]
                score = topk_weights.to(PRED_DTYPE) * sel      # [T, top_k]
                keep = score.topk(keep_k, dim=-1, largest=True).indices  # [T, keep_k]
                # COMPUTE-SAVING prune: drop the (top_k-keep_k) lowest-scored
                # slots ENTIRELY by compacting to [T, keep_k]. Dropped experts
                # never enter moe_align_block_size -> their GEMM never launches.
                # keep_k constant -> shape static (CUDA-graph safe). No renorm:
                # kept weights are the router's originals, so the numerical
                # output is identical to zeroing the dropped slots.
                kwargs["topk_ids"] = topk_ids.gather(1, keep)
                kwargs["topk_weights"] = topk_weights.gather(1, keep)

        return orig_forward(*args, **kwargs)

    return pruned_forward


def _resolve_keep_k(ckpt_path) -> int:
    """env GLM_PRUNE_KEEP_K > <ckpt_path>/config.json:glm_prune_keep_k > 8 (off)."""
    env = os.environ.get("GLM_PRUNE_KEEP_K")
    if env is not None:
        try:
            return int(env)
        except ValueError:
            print(f"[glm_prune] invalid GLM_PRUNE_KEEP_K={env!r}, ignoring", flush=True)
    if ckpt_path:
        cfg = os.path.join(ckpt_path, "config.json")
        if os.path.exists(cfg):
            try:
                with open(cfg, encoding="utf-8") as f:
                    v = json.load(f).get("glm_prune_keep_k")
                if v is not None:
                    return int(v)
            except Exception as e:  # pragma: no cover - defensive
                print(f"[glm_prune] cannot read glm_prune_keep_k from {cfg}: {e}",
                      flush=True)
    return DEFAULT_TOP_K


def _resolve_pred_dir(ckpt_path) -> str:
    """env GLM_PRUNE_PRED_DIR > <ckpt_path>/predictors."""
    env = os.environ.get("GLM_PRUNE_PRED_DIR")
    if env:
        return env
    return os.path.join(ckpt_path or "", "predictors")


def maybe_install_glm_prune(py_model, ckpt_path=None) -> None:
    """Install pruning on every MoE layer of `py_model` if enabled.

    Enabled when the resolved keep_k < top_k (8); otherwise a zero-cost no-op,
    so other models sharing the DeepSeekV2 path are unaffected. Safe to call
    unconditionally from DeepSeekV2._create_python_model.
    """
    keep_k = _resolve_keep_k(ckpt_path)
    if keep_k >= DEFAULT_TOP_K:
        return
    pred_dir = _resolve_pred_dir(ckpt_path)

    try:
        from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer
    except Exception as e:  # pragma: no cover - defensive
        print(f"[glm_prune] cannot import GenericMoeLayer, skip: {e}", flush=True)
        return

    layers = getattr(py_model, "layers", None)
    if layers is None:
        print("[glm_prune] py_model has no .layers, skip", flush=True)
        return

    n = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if not isinstance(mlp, GenericMoeLayer):
            continue
        layer_idx = getattr(layer, "layer_idx", None)
        if layer_idx is None:
            continue
        top_k = int(getattr(mlp, "top_k", DEFAULT_TOP_K))
        if keep_k >= top_k:
            continue
        fused_moe = getattr(mlp, "fused_moe", None)
        if fused_moe is None:
            continue
        holder = _PredictorHolder(int(layer_idx), pred_dir)
        orig_forward = fused_moe.forward
        fused_moe.forward = _make_pruned_fused_moe_forward(
            orig_forward, holder, keep_k, top_k
        )
        n += 1

    print(
        f"[glm_prune] installed on {n} MoE layers "
        f"(keep_k={keep_k}, pred_dir={pred_dir})",
        flush=True,
    )
