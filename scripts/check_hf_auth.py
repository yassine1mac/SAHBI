#!/usr/bin/env python3
"""Verify HuggingFace authentication and access to all SAHBI datasets."""

from __future__ import annotations

import os
import sys

import yaml
from huggingface_hub import HfApi, HfFolder


def main() -> int:
    token = HfFolder.get_token() or os.environ.get("HF_TOKEN")

    print("=" * 55)
    print("  SAHBI — HuggingFace Authentication Check")
    print("=" * 55)
    print()

    # --- token check ---
    if not token:
        print("Token : MISSING")
        print()
        print("Not authenticated. Run `huggingface-cli login`")
        print("or set the HF_TOKEN environment variable.")
        return 1

    print(f"Token : {token[:10]}...")

    # --- whoami ---
    api = HfApi()
    try:
        user = api.whoami(token=token)
        print(f"User  : {user['name']}")
    except Exception as exc:
        print(f"User  : ERROR — {exc}")
        return 1

    # --- load dataset list from config ---
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "train_config.yaml")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        dataset_specs = cfg["data"]["datasets"]
    except Exception as exc:
        print(f"\nCould not read config: {exc}")
        return 1

    # --- check each dataset ---
    print()
    print(f"{'Dataset':<50} {'Status'}")
    print("-" * 55)

    all_ok = True
    for spec in dataset_specs:
        name = spec["name"]
        try:
            api.dataset_info(name, token=token)
            status = "\u2705 accessible"
        except Exception as exc:
            status = f"\u274c {exc}"
            all_ok = False
        print(f"{name:<50} {status}")

    print("-" * 55)
    if all_ok:
        print("\nAll checks passed. You are ready to train.")
    else:
        print("\nSome datasets are not accessible.")
        print("Make sure you have accepted the gated dataset terms on the HF Hub.")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
