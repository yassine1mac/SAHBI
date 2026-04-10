"""SAHBI training entrypoint.

Reads every hyperparameter from ``configs/train_config.yaml`` and launches a
Whisper + LoRA fine-tuning run. Designed to work unchanged on a Colab T4
(single GPU, fp16) or on a local CUDA box — no CLI flags beyond ``--config``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, HfFolder

from src.data import (
    DataCollatorSpeechSeq2SeqWithPadding,
    build_preprocessor,
    load_and_concatenate_datasets,
)
from src.model import build_model_and_processor
from src.training import build_trainer


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    # -- HF authentication (fail fast) ------------------------------------
    token = HfFolder.get_token() or os.environ.get("HF_TOKEN")
    if not token:
        print(
            "[SAHBI] ERROR: Not authenticated with HuggingFace.\n"
            "  Some datasets are gated and require a token.\n"
            "  Run `huggingface-cli login` or set the HF_TOKEN env var.",
            file=sys.stderr,
        )
        sys.exit(1)
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    try:
        user_info = HfApi().whoami(token=token)
        print(f"[SAHBI] Authenticated as: {user_info['name']}")
    except Exception as exc:
        print(f"[SAHBI] ERROR: HF token is invalid — {exc}", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Train SAHBI Whisper+LoRA on Darija")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to the YAML training config",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_cfg = cfg["project"]
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    training_cfg = cfg["training"]

    output_dir = project_cfg["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # -- data --------------------------------------------------------------
    datasets = load_and_concatenate_datasets(
        dataset_specs=data_cfg["datasets"],
        text_candidates=data_cfg["text_columns"],
        audio_column=data_cfg["audio_column"],
        sampling_rate=data_cfg["sampling_rate"],
        test_size=data_cfg["test_size"],
        shuffle_seed=data_cfg["shuffle_seed"],
    )

    # -- model -------------------------------------------------------------
    model, processor = build_model_and_processor(
        base_model=model_cfg["base_model"],
        language=model_cfg["language"],
        task=model_cfg["task"],
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        lora_bias=lora_cfg["bias"],
        gradient_checkpointing=training_cfg["gradient_checkpointing"],
    )

    # -- preprocess --------------------------------------------------------
    prepare = build_preprocessor(
        processor=processor, sampling_rate=data_cfg["sampling_rate"]
    )
    datasets = datasets.map(
        prepare,
        remove_columns=datasets["train"].column_names,
        num_proc=1,
        desc="Extracting log-mel features",
    )

    min_s = data_cfg.get("min_input_length_s", 1.0)
    max_s = data_cfg.get("max_input_length_s", 30.0)
    datasets = datasets.filter(
        lambda length: min_s <= length <= max_s,
        input_columns=["input_length"],
    )

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # -- trainer -----------------------------------------------------------
    trainer = build_trainer(
        model=model,
        processor=processor,
        train_dataset=datasets["train"],
        eval_dataset=datasets["test"],
        data_collator=collator,
        training_cfg=training_cfg,
        output_dir=output_dir,
        seed=project_cfg.get("seed", 42),
    )

    trainer.train()

    # Save final adapter + processor side-by-side for push_to_hub.py
    final_dir = os.path.join(output_dir, "final")
    trainer.model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print(f"[SAHBI] Training done. Adapter saved to: {final_dir}")


if __name__ == "__main__":
    main()
