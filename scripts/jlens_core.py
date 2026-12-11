"""Minimal Jacobian-lens (J-lens) readout for HF Qwen3.5/3.6 models.

Re-implements the readout of Anthropic's reference library
(github.com/anthropics/jacobian-lens) from its documented file format, using
only torch + transformers:

    lens_l(h) = unembed(J_l @ h),   unembed = final RMSNorm + lm_head

Lens files (Neuronpedia, HF repo ``neuronpedia/jacobian-lens``) are torch.save
dicts: {"J": {layer: fp16 [d, d]}, "d_model", "n_prompts", ...}. They are
loaded with ``weights_only=True`` (no code execution).

Residuals are captured with forward hooks on the decoder blocks (block
outputs, i.e. pre-final-norm), matching the reference ``ActivationRecorder``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from torch import nn

_LAYOUT_PATHS = ("model.language_model", "model", "language_model")


def _resolve(obj, path: str):
    return functools.reduce(getattr, path.split("."), obj)


@dataclass
class LensModel:
    hf: nn.Module
    tokenizer: object
    text_module: nn.Module
    layers: nn.ModuleList
    final_norm: nn.Module
    lm_head: nn.Module
    n_layers: int
    d_model: int

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device


def wrap_hf(hf_model: nn.Module, tokenizer) -> LensModel:
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    for path in _LAYOUT_PATHS:
        try:
            text = _resolve(hf_model, path)
        except AttributeError:
            continue
        if all(hasattr(text, a) for a in ("layers", "norm", "embed_tokens")):
            cfg = hf_model.config.get_text_config()
            return LensModel(
                hf=hf_model,
                tokenizer=tokenizer,
                text_module=text,
                layers=text.layers,
                final_norm=text.norm,
                lm_head=hf_model.lm_head,
                n_layers=cfg.num_hidden_layers,
                d_model=cfg.hidden_size,
            )
    raise ValueError(f"could not find the text decoder in {type(hf_model).__name__}")


class JLens:
    """Per-layer transport matrices J_l (kept fp16 on device, applied in fp32)."""

    def __init__(self, path: str, device: torch.device | str, name: str = "jlens"):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if "J" not in ckpt:
            raise ValueError(f"{path}: not a lens file (keys {sorted(ckpt)})")
        self.name = name
        self.J = {int(l): J.to(device=device, dtype=torch.float16) for l, J in ckpt["J"].items()}
        self.source_layers = sorted(self.J)
        self.d_model = int(ckpt["d_model"])
        self.n_prompts = ckpt.get("n_prompts")
        self.provenance = ckpt.get("provenance")

    def transport(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        return h.float() @ self.J[layer].float().T


class IdentityLens:
    """Logit-lens baseline (J = I)."""

    name = "logitlens"

    def __init__(self, n_layers: int):
        self.source_layers = list(range(n_layers - 1))

    def transport(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        return h.float()


@torch.no_grad()
def capture_residuals(model: LensModel, input_ids: list[int] | torch.Tensor) -> dict[int, torch.Tensor]:
    """One forward pass; returns {layer: [T, d] bf16} block outputs for every layer."""
    if not torch.is_tensor(input_ids):
        input_ids = torch.tensor([input_ids], dtype=torch.long)
    input_ids = input_ids.to(model.device)
    acts: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(i):
        def hook(module, inputs, output):
            t = output if torch.is_tensor(output) else output[0]
            acts[i] = t[0].detach()

        return hook

    try:
        for i, block in enumerate(model.layers):
            handles.append(block.register_forward_hook(make_hook(i)))
        model.text_module(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return acts


def normed(model: LensModel, x: torch.Tensor) -> torch.Tensor:
    """Final RMSNorm applied to a (transported) residual; returns lm_head dtype."""
    return model.final_norm(x.to(model.lm_head.weight.dtype))


def selected_logits(model: LensModel, x_normed: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Logits for a subset of vocabulary rows only: [T, n_sel] (fp32)."""
    W = model.lm_head.weight[token_ids]  # [n_sel, d]
    return (x_normed @ W.T).float()


def full_logits(model: LensModel, x_normed: torch.Tensor) -> torch.Tensor:
    return model.lm_head(x_normed).float()


def ranks_of(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Full-vocab rank (0 = top) of each token in ``token_ids`` at every row."""
    target = logits[:, token_ids]  # [T, n]
    return (logits.unsqueeze(1) > target.unsqueeze(2)).sum(-1)  # [T, n]
