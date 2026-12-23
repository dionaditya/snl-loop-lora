"""Save/load LoopMax-style draft-head checkpoints (no frozen target weights)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from ..models.profiles import PROFILES, TargetProfile
from .drafter import DraftConfig, DraftHead


DRAFTER_ARCHITECTURE = "sensenova_draft_head"


def save_drafter(directory: str | Path, head: DraftHead, profile: TargetProfile,
                 metrics: Optional[Dict[str, Any]] = None,
                 block_size: int = 16) -> Path:
    """Write ``drafter.safetensors`` + ``metadata.json`` + ``draft_config.json``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    save_file(tensors, str(directory / "drafter.safetensors"),
              metadata={"format": "pt", "architecture": DRAFTER_ARCHITECTURE})
    dtype_name = ("bfloat16" if next(head.parameters()).dtype == torch.bfloat16 else
                  "float16" if next(head.parameters()).dtype == torch.float16 else "float32")
    cfg = head.cfg.to_dict()
    metadata = {
        "format_version": 2,
        "smoke_test_only": False,
        "contract": {
            "memory_prefix": "position < anchor",
            "mask_embedding": "frozen_target_lookup",
            "label_alignment": "same_position",
            "config": {
                "target_model": profile.model_id,
                "target_revision": profile.revision,
                "architecture": DRAFTER_ARCHITECTURE,
                "drafter_architecture": DRAFTER_ARCHITECTURE,
                "memory_loop": profile.full_depth,
                "block_size": int(block_size),
                "mask_token_id": 0,
                "dtype": dtype_name,
                "hidden_size": profile.hidden_size,
                "vocab_size": profile.vocab_size,
                "shallow_depth": profile.shallow_depth,
            },
        },
        "drafter_architecture_config": cfg,
        "metrics": metrics or {},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (directory / "draft_config.json").write_text(json.dumps(cfg, indent=2))
    return directory


def read_config(directory: str | Path, profile: Optional[TargetProfile] = None
                ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read and validate checkpoint metadata.

    Returns ``(contract_config, drafter_config_dict)``.  Compatible in spirit
    with LoopMax's inference/checkpoint.py, specific to the draft-head adapter.
    """
    directory = Path(directory)
    meta_path = directory / "metadata.json"
    if not meta_path.exists():
        raise ValueError(f"Not a LoopMax checkpoint directory (missing metadata.json): {directory}")
    metadata = json.loads(meta_path.read_text())
    if metadata.get("format_version") != 2 or metadata.get("smoke_test_only"):
        raise ValueError("Expected a trained v2 LoopMax checkpoint")
    contract = metadata.get("contract", {})
    for key, expected in {
        "memory_prefix": "position < anchor",
        "mask_embedding": "frozen_target_lookup",
        "label_alignment": "same_position",
    }.items():
        if contract.get(key) != expected:
            raise ValueError(f"Invalid checkpoint contract: {key}")
    cfg = contract.get("config", {})
    if profile is None:
        profile = PROFILES.get(cfg.get("target_model"))
        if profile is None:
            raise ValueError(f"Unknown checkpoint target: {cfg.get('target_model')}")
    if (cfg.get("target_model") != profile.model_id
            or cfg.get("target_revision") != profile.revision
            or cfg.get("drafter_architecture", DRAFTER_ARCHITECTURE) != DRAFTER_ARCHITECTURE
            or cfg.get("architecture") != DRAFTER_ARCHITECTURE
            or cfg.get("memory_loop") != profile.full_depth
            or cfg.get("dtype") not in ("bfloat16", "float16", "float32")):
        raise ValueError(
            f"Incompatible draft head for {profile.model_id}@{profile.revision}: {cfg}"
        )
    drafter_cfg = metadata.get("drafter_architecture_config")
    if drafter_cfg is None and (directory / "draft_config.json").exists():
        drafter_cfg = json.loads((directory / "draft_config.json").read_text())
    if not isinstance(drafter_cfg, dict):
        raise ValueError("Checkpoint is missing drafter_architecture_config")
    return cfg, drafter_cfg


def check_weights(path: Path, expected: Dict[str, torch.Tensor], saved_dtype: str) -> None:
    """Validate keys/shapes/dtypes from the safetensors header before loading."""
    dtype_map = {"bfloat16": "BF16", "float16": "F16", "float32": "F32"}
    dtype_name = dtype_map[saved_dtype]
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(expected):
            missing = sorted(set(expected) - set(handle.keys()))
            extra = sorted(set(handle.keys()) - set(expected))
            raise ValueError(f"Checkpoint keys differ: missing={missing[:5]} extra={extra[:5]}")
        for key, tensor in expected.items():
            saved = handle.get_slice(key)
            if tuple(saved.get_shape()) != tuple(tensor.shape) or saved.get_dtype() != dtype_name:
                raise ValueError(
                    f"Incompatible checkpoint tensor {key}: saved {saved.get_dtype()} "
                    f"{tuple(saved.get_shape())}, expected {dtype_name} {tuple(tensor.shape)}"
                )


def load_drafter(target_model: torch.nn.Module, profile: TargetProfile,
                 directory: str | Path, *, device=None,
                 dtype: Optional[torch.dtype] = None) -> DraftHead:
    """Build a DraftHead from checkpoint metadata and load its weights."""
    directory = Path(directory)
    cfg, drafter_cfg = read_config(directory, profile)
    draft_cfg = DraftConfig.from_dict(drafter_cfg)
    if draft_cfg.hidden_size != profile.hidden_size:
        raise ValueError(
            f"Draft hidden_size {draft_cfg.hidden_size} != target {profile.hidden_size}"
        )
    if device is None:
        device = next(target_model.parameters()).device
    if dtype is None:
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[cfg.get("dtype", "bfloat16")]
    head = DraftHead(draft_cfg).to(device=device, dtype=dtype)
    path = directory / "drafter.safetensors"
    check_weights(path, head.state_dict(), cfg["dtype"])
    state = load_file(str(path), device=str(device))
    head.load_state_dict(state, strict=True)
    return head.eval().requires_grad_(False)
