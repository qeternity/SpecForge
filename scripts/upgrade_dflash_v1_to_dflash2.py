#!/usr/bin/env python3
"""Convert a complete DFlash v1 HF checkpoint into a DFlash2 warm start.

Every inherited tensor must load exactly.  The only permitted missing tensors
are DFlash2's grouped convolutions and candidate selector.  Convolutions are
reset to exact identity operations.  Selector codebooks retain deterministic
random initialization while its hidden projection starts at zero, so the
initial transition score is zero and selection falls back to v1 unary logits.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import torch


def _method_config(config: Any) -> dict:
    return dict(getattr(config, "dflash_config", None) or {})


def _block_size(config: Any) -> int:
    value = getattr(config, "block_size", None)
    if value is None:
        value = _method_config(config).get("block_size")
    return int(value)


def _geometry(config: Any) -> dict:
    method = _method_config(config)
    fields = (
        "hidden_size",
        "intermediate_size",
        "head_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "num_hidden_layers",
        "num_target_layers",
        "vocab_size",
        "sliding_window",
        "use_sliding_window",
    )
    return {
        **{field: getattr(config, field, None) for field in fields},
        "block_size": _block_size(config),
        "layer_types": list(getattr(config, "layer_types", None) or []),
        "target_layer_ids": list(method.get("target_layer_ids") or []),
        "mask_token_id": method.get("mask_token_id"),
    }


def _new_dflash2_keys(model: torch.nn.Module) -> set[str]:
    return {
        key
        for key in model.state_dict()
        if key.startswith("candidate_selector.")
        or ".attention_conv." in key
        or ".mlp_conv." in key
    }


def _initialize_identity_convolutions(model: torch.nn.Module) -> None:
    from specforge.modeling.draft.dflash2 import DFlashGroupedConv

    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, DFlashGroupedConv):
                continue
            module.base_kernel.zero_()
            module.base_kernel[:, 0].fill_(1.0)
            module.kernel_projection.weight.zero_()


def _initialize_zero_effect_selector(model: torch.nn.Module) -> None:
    selector = getattr(model, "candidate_selector", None)
    if selector is None:
        raise ValueError("DFlash2 target has no candidate_selector")
    with torch.no_grad():
        selector.hidden_projection.weight.zero_()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dflash2-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
    from specforge.training.model_loading import load_draft_config_source

    source_config = load_draft_config_source(
        args.source,
        cache_dir=args.cache_dir,
        trust_remote_code=False,
    )
    source_architectures = list(getattr(source_config, "architectures", None) or [])
    if source_architectures != ["DFlashDraftModel"]:
        raise ValueError(
            "source must be a DFlashDraftModel checkpoint, got "
            f"{source_architectures!r}"
        )

    target_config = AutoDraftModelConfig.from_file(args.dflash2_config)
    target_architectures = list(getattr(target_config, "architectures", None) or [])
    if target_architectures != ["DFlash2DraftModel"]:
        raise ValueError(
            "--dflash2-config must select DFlash2DraftModel, got "
            f"{target_architectures!r}"
        )

    source_geometry = _geometry(source_config)
    target_geometry = _geometry(target_config)
    if source_geometry != target_geometry:
        differences = {
            key: {"source": source_geometry.get(key), "target": target_geometry.get(key)}
            for key in sorted(source_geometry.keys() | target_geometry.keys())
            if source_geometry.get(key) != target_geometry.get(key)
        }
        raise ValueError(
            "DFlash v1 and DFlash2 backbone geometry differs: "
            + json.dumps(differences, sort_keys=True)
        )

    torch.manual_seed(args.seed)
    model, loading_info = AutoDraftModel.from_pretrained(
        args.source,
        config=target_config,
        cache_dir=args.cache_dir,
        trust_remote_code=False,
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
    )
    missing = set(loading_info.get("missing_keys") or [])
    unexpected = set(loading_info.get("unexpected_keys") or [])
    mismatched = loading_info.get("mismatched_keys") or []
    expected_missing = _new_dflash2_keys(model)
    if unexpected or mismatched or missing != expected_missing:
        raise ValueError(
            "unsafe DFlash2 conversion: "
            f"missing={sorted(missing)}, expected_missing={sorted(expected_missing)}, "
            f"unexpected={sorted(unexpected)}, mismatched={mismatched}"
        )

    _initialize_identity_convolutions(model)
    _initialize_zero_effect_selector(model)
    os.makedirs(args.output_dir, exist_ok=False)
    model.save_pretrained(args.output_dir, safe_serialization=True)

    report = {
        "source": args.source,
        "dflash2_config": os.path.abspath(args.dflash2_config),
        "seed": args.seed,
        "inherited_tensor_count": len(model.state_dict()) - len(expected_missing),
        "initialized_dflash2_keys": sorted(expected_missing),
        "selector_initialization": {
            "codebooks": "seeded_random",
            "hidden_projection": "zeros",
        },
        "geometry": target_geometry,
    }
    with open(
        os.path.join(args.output_dir, "dflash2_upgrade_report.json"),
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")

    reloaded, verification = AutoDraftModel.from_pretrained(
        args.output_dir,
        output_loading_info=True,
        torch_dtype=torch.bfloat16,
    )
    del reloaded
    if any(verification.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"saved DFlash2 checkpoint failed strict reload: {verification}")

    print(
        f"Converted {args.source!r} to {args.output_dir!r}; "
        f"inherited={report['inherited_tensor_count']}, "
        f"initialized={len(expected_missing)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
