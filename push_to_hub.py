"""Merge the SAHBI LoRA adapter into Whisper and push to the HuggingFace Hub.

Steps:
1. Load base Whisper + the trained adapter from ``--adapter-path``.
2. Call ``peft.PeftModel.merge_and_unload`` to fold the LoRA weights into
   the base model.
3. Save the merged model and processor locally, then push to the configured
   Hub repo along with the project README as model card.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA and push SAHBI to the Hub")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument(
        "--adapter-path",
        type=str,
        required=True,
        help="Path to the trained LoRA adapter (e.g. outputs/.../final)",
    )
    parser.add_argument(
        "--merged-dir",
        type=str,
        default="./outputs/sahbi-merged",
        help="Local directory where the merged model will be saved",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Override the Hub repo id from the config",
    )
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_model_id = cfg["model"]["base_model"]
    repo_id = args.repo_id or cfg["project"]["hub_repo_id"]

    merged_dir = Path(args.merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SAHBI] Loading base model: {base_model_id}")
    base = WhisperForConditionalGeneration.from_pretrained(base_model_id)
    base.config.forced_decoder_ids = None
    base.config.suppress_tokens = []

    print(f"[SAHBI] Loading adapter from: {args.adapter_path}")
    model = PeftModel.from_pretrained(base, args.adapter_path)

    print("[SAHBI] Merging LoRA weights into base model")
    merged = model.merge_and_unload()

    print(f"[SAHBI] Saving merged model to: {merged_dir}")
    merged.save_pretrained(merged_dir)

    processor = WhisperProcessor.from_pretrained(
        base_model_id,
        language=cfg["model"]["language"],
        task=cfg["model"]["task"],
    )
    processor.save_pretrained(merged_dir)

    readme_src = Path("README.md")
    if readme_src.exists():
        shutil.copy(readme_src, merged_dir / "README.md")

    print(f"[SAHBI] Pushing to Hub repo: {repo_id}")
    api = HfApi()
    api.create_repo(repo_id=repo_id, exist_ok=True, private=args.private)
    api.upload_folder(folder_path=str(merged_dir), repo_id=repo_id)
    print("[SAHBI] Done.")


if __name__ == "__main__":
    main()
