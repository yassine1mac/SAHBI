"""Standalone WER evaluation script for a trained SAHBI checkpoint.

Loads the test split from the same concatenation used at training time and
computes WER on it. Works with either a merged Hub model or a local
``base_model + adapter_path`` pair.
"""

from __future__ import annotations

import argparse

import evaluate as hf_evaluate
import yaml
from tqdm import tqdm

from src.data import load_and_concatenate_datasets, clean_text
from src.inference import SahbiTranscriber


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAHBI on the held-out test split")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF repo id for a merged model, or local path to a LoRA adapter",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Base Whisper model id (only needed if --model is a LoRA adapter)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of test samples")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    datasets = load_and_concatenate_datasets(
        dataset_specs=data_cfg["datasets"],
        text_candidates=data_cfg["text_columns"],
        audio_column=data_cfg["audio_column"],
        sampling_rate=data_cfg["sampling_rate"],
        test_size=data_cfg["test_size"],
        shuffle_seed=data_cfg["shuffle_seed"],
    )
    test_ds = datasets["test"]
    if args.limit:
        test_ds = test_ds.select(range(min(args.limit, len(test_ds))))

    transcriber = SahbiTranscriber.from_pretrained(
        model_id_or_path=args.model,
        base_model=args.base_model,
    )

    wer_metric = hf_evaluate.load("wer")
    preds, refs = [], []
    for sample in tqdm(test_ds, desc="Transcribing test split"):
        audio = sample["audio"]
        hyp = transcriber.transcribe(audio["array"], sampling_rate=audio["sampling_rate"])
        preds.append(clean_text(hyp))
        refs.append(clean_text(sample["sentence"]))

    wer = 100.0 * wer_metric.compute(predictions=preds, references=refs)
    print(f"[SAHBI] WER on {len(preds)} test samples: {wer:.2f}%")


if __name__ == "__main__":
    main()
