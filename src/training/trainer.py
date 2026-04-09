"""Training loop assembly for SAHBI.

Wraps a HuggingFace ``Seq2SeqTrainer`` with the arguments read from
``configs/train_config.yaml`` and a WER-based ``compute_metrics`` callback.
The trainer is Whisper + PEFT/LoRA aware: ``label_names`` is forced and
``remove_unused_columns`` is disabled so the collator receives the raw
``input_features``/``labels`` fields.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import evaluate
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments


def build_compute_metrics(processor) -> Callable[[Any], Dict[str, float]]:
    """Return a ``compute_metrics`` callable that outputs ``{"wer": ...}``."""
    wer_metric = evaluate.load("wer")
    tokenizer = processor.tokenizer

    def _compute(pred) -> Dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # Replace -100 with pad_token_id so decoding works.
        label_ids[label_ids == -100] = tokenizer.pad_token_id

        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = 100.0 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    return _compute


def build_trainer(
    model,
    processor,
    train_dataset,
    eval_dataset,
    data_collator,
    training_cfg: Dict[str, Any],
    output_dir: str,
    seed: int = 42,
) -> Seq2SeqTrainer:
    """Assemble a ``Seq2SeqTrainer`` from a plain dict of hyperparameters."""
    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        seed=seed,
        per_device_train_batch_size=training_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=training_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=float(training_cfg["learning_rate"]),
        warmup_steps=training_cfg["warmup_steps"],
        max_steps=training_cfg["max_steps"],
        fp16=training_cfg["fp16"],
        evaluation_strategy="steps",
        eval_steps=training_cfg["eval_steps"],
        save_steps=training_cfg["save_steps"],
        logging_steps=training_cfg["logging_steps"],
        save_total_limit=training_cfg["save_total_limit"],
        predict_with_generate=training_cfg["predict_with_generate"],
        generation_max_length=training_cfg["generation_max_length"],
        gradient_checkpointing=training_cfg["gradient_checkpointing"],
        remove_unused_columns=training_cfg["remove_unused_columns"],
        label_names=list(training_cfg["label_names"]),
        report_to=training_cfg.get("report_to", "none"),
        load_best_model_at_end=training_cfg.get("load_best_model_at_end", True),
        metric_for_best_model=training_cfg.get("metric_for_best_model", "wer"),
        greater_is_better=training_cfg.get("greater_is_better", False),
    )

    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(processor),
        tokenizer=processor.feature_extractor,
    )
    return trainer
