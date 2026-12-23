"""Pinned Transformers snapshots shared by preparation, training and inference.

Adapted from haiquanlu/LoopMax (Apache-2.0), extended with the
SenseNova-Loop-9B profile (shared-loop backbone, dual-stream mHC residual
routing, hybrid linear/full attention).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Optional

HUGINN_MODEL = "tomg-group-umd/huginn-0125"
SENSENOVA_MODEL = "sensenova/SenseNova-Loop-9B"


@dataclass(frozen=True)
class TargetProfile:
    model_id: str
    revision: str
    layers: int                 # physical transformer layers
    hidden_size: int
    vocab_size: int             # model embedding rows (may be padded vs tokenizer)
    full_depth: int             # number of full-loop executions (loop passes)
    shallow_depth: int          # number of loops used by the shallow drafter pass
    config_hash: str
    tokenizer_hash: str = ""
    architecture: str = "ouro_attention"
    eos_token_ids: tuple[int, ...] = ()
    loop_start: int = 0
    loop_end: int = 0

    @property
    def num_executions(self) -> int:
        """Number of layer-executions (virtual cache slots) per forward."""
        if self.architecture == "sensenova_loop":
            return (self.loop_start
                    + (self.loop_end - self.loop_start) * self.full_depth
                    + (self.layers - self.loop_end))
        return self.layers


# SenseNova-Loop-9B execution plan: 0..3, 4..27 x2, 28..31 => 4 + 48 + 4 = 56.
SENSENOVA_PROFILE = TargetProfile(
    model_id=SENSENOVA_MODEL,
    revision="ca05fa026b14e19a897afaa0c38d07809e84aabb",
    layers=32,
    hidden_size=4096,
    vocab_size=248320,
    full_depth=2,
    shallow_depth=1,
    config_hash="614dbd44b3a7fba8cd3adf5118b91ee40d51765b874de9dfadf67ea4e16ba68e",
    tokenizer_hash="06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    architecture="sensenova_loop",
    # <|im_end|> is the chat turn stop / top-level eos; <|endoftext|> is the
    # pad token and text_config.eos_token_id.
    eos_token_ids=(248046, 248044),
    loop_start=4,
    loop_end=28,
)

PROFILES = {p.model_id: p for p in (
    TargetProfile("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
                  24, 2048, 49152, 4, 1,
                  "ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3",
                  "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"),
    TargetProfile("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd",
                  48, 2048, 49152, 4, 1,
                  "23b5c6942a9f0ca8619fb15acfaca93e02c169cdc4e03dbceb4d8a2df145697a",
                  "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d"),
    TargetProfile(HUGINN_MODEL, "bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                  8, 5280, 65536, 32, 8,
                  "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c",
                  "9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308"),
    SENSENOVA_PROFILE,
)}


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_snapshot(profile: TargetProfile, local_path: Optional[str] = None,
                     *, tokenizer_only: bool = False, token: Optional[str] = None) -> Path:
    """Return a local snapshot directory, optionally downloading it.

    When ``local_path`` is given no download is attempted; hashes are still
    checked unless ``SNL_SKIP_HASH_CHECK=1`` is set.  The pinned revision is
    always used for downloads, so first-run shapes match the audited model.
    """
    if local_path is None:
        from huggingface_hub import snapshot_download

        files = ["*.json", "*.txt", "*.jinja", "*.py"]
        if not tokenizer_only:
            files.append("*.safetensors")
        local_path = snapshot_download(
            profile.model_id,
            revision=profile.revision,
            allow_patterns=files,
            token=token or os.environ.get("HF_TOKEN") or None,
        )
    path = Path(local_path).expanduser().resolve()
    if os.environ.get("SNL_SKIP_HASH_CHECK") != "1":
        for name, expected in (("config.json", profile.config_hash),
                               ("tokenizer.json", profile.tokenizer_hash)):
            if not expected:
                continue
            file_path = path / name
            if not file_path.exists():
                raise ValueError(f"Missing {name} in {path}")
            actual = _hash_file(file_path)
            if actual != expected:
                raise ValueError(
                    f"{name} does not match {profile.model_id}@{profile.revision} "
                    f"(got {actual[:12]}, expected {expected[:12]}). "
                    "Set SNL_SKIP_HASH_CHECK=1 only if you intentionally changed the snapshot."
                )
    return path


def load_tokenizer(profile: TargetProfile, path: Path, *, token: Optional[str] = None):
    if profile.architecture == "sensenova_loop":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(path), trust_remote_code=True, local_files_only=True,
            token=token or os.environ.get("HF_TOKEN") or None,
        )
    else:
        from transformers import GPT2TokenizerFast, PreTrainedTokenizerFast

        huginn = profile.model_id == HUGINN_MODEL
        tokenizer_class = PreTrainedTokenizerFast if huginn else GPT2TokenizerFast
        tokenizer = tokenizer_class.from_pretrained(str(path), local_files_only=True)
        if len(tokenizer) != profile.vocab_size:
            raise ValueError(f"Unexpected vocabulary for {profile.model_id}: {len(tokenizer)}")
    tokenizer.truncation_side = "right"
    return tokenizer


def _enforce_sensenova_precision(model, device) -> None:
    """Keep the dual-stream mHC routing matrices in FP32.

    ``MHCRouter.forward`` raises if its parameters are not FP32.  The dense
    loader normally preserves ``_keep_in_fp32_modules``, but quantized or
    partially cast loads can leave them in BF16; enforce it explicitly.
    """
    import torch

    for module in model.modules():
        if module.__class__.__name__ == "MHCRouter":
            module.weight.data = module.weight.data.to(device=device, dtype=torch.float32)
            module.bias.data = module.bias.data.to(device=device, dtype=torch.float32)
    for name, param in model.named_parameters():
        if name.endswith("loop_gate.logits"):
            param.data = param.data.to(device=device, dtype=torch.float32)


def load_model(profile: TargetProfile, path: Path, *, device, dtype, token: Optional[str] = None):
    """Load the frozen target model for the given profile."""
    if profile.architecture == "sensenova_loop":
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            str(path),
            trust_remote_code=True,
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=True,
            use_safetensors=True,
            token=token or os.environ.get("HF_TOKEN") or None,
        )
        model = model.to(device).eval().requires_grad_(False)
        _enforce_sensenova_precision(model, device)
        from .fast_mhc import patch_mhc_modules
        from .fast_linear import patch_linear_attention
        from .fast_norm import patch_rmsnorm

        patch_mhc_modules(model)
        patch_linear_attention(model)
        if device.type == "cuda":
            patch_rmsnorm(model)
        # Sanity checks against the pinned SenseNova-Loop-9B revision.
        lm = model.model.language_model
        plan = tuple(getattr(lm, "_loop_plan", ()))
        expected = profile.num_executions
        if len(plan) != expected:
            raise ValueError(
                f"Unexpected execution plan length {len(plan)} for {profile.model_id}; "
                f"expected {expected} (see SENSENOVA_LOOPMAX_AUDIT.md)"
            )
        cfg = model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        if (text_cfg.hidden_size, text_cfg.num_hidden_layers, text_cfg.vocab_size) != (
                profile.hidden_size, profile.layers, profile.vocab_size):
            raise ValueError(f"Unexpected target dimensions for {profile.model_id}")
        return model

    # Ouro / Huginn reference paths: only available when the LoopMax backbone
    # port is importable alongside this package.
    try:
        from .backbones.huginn import RavenForCausalLM as target_class  # type: ignore
    except Exception:
        target_class = None
    if profile.model_id != HUGINN_MODEL:
        try:
            from .backbones.ouro import OuroForCausalLM as target_class  # type: ignore
        except Exception as exc:  # pragma: no cover - optional reference path
            raise NotImplementedError(
                "This vendored copy only ships the SenseNova-Loop-9B loader. "
                "Install upstream haiquanlu/LoopMax to load Ouro/Huginn targets."
            ) from exc
    if target_class is None:
        raise NotImplementedError(
            "This vendored copy only ships the SenseNova-Loop-9B loader. "
            "Install upstream haiquanlu/LoopMax to load Ouro/Huginn targets."
        )
    model, info = target_class.from_pretrained(
        str(path), dtype=dtype, attn_implementation="sdpa", local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete target weights for {profile.model_id}: {info}")
    return model.to(device).eval().requires_grad_(False)
