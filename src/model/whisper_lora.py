"""Whisper + LoRA model factory for SAHBI.

Builds an ``openai/whisper-small`` encoder-decoder wrapped with a ``peft``
``LoraConfig`` that targets the attention projections and the MLP layers of
every Whisper block. Only the LoRA adapters are trained; the base weights
stay frozen, which keeps VRAM usage low enough for a Colab T4.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


def build_model_and_processor(
    base_model: str,
    language: str,
    task: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: List[str],
    lora_bias: str = "none",
    gradient_checkpointing: bool = True,
) -> Tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    """Return a PEFT-wrapped Whisper model and its matching processor.

    Forced decoder ids are cleared so that the tokenizer-side prompt
    (language/task) is used during training, as recommended by the
    HuggingFace Whisper fine-tuning guide.
    """
    processor = WhisperProcessor.from_pretrained(
        base_model, language=language, task=task
    )

    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []

    if gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        # PEFT requires input grads to propagate through a frozen base model.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=lora_bias,
        target_modules=list(target_modules),
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, processor


def load_peft_model(
    base_model: str,
    adapter_path: str,
    language: str = "arabic",
    task: str = "transcribe",
) -> Tuple[PeftModel, WhisperProcessor]:
    """Load a trained LoRA adapter on top of the base Whisper model."""
    processor = WhisperProcessor.from_pretrained(
        base_model, language=language, task=task
    )
    base = WhisperForConditionalGeneration.from_pretrained(base_model)
    base.config.forced_decoder_ids = None
    base.config.suppress_tokens = []
    model = PeftModel.from_pretrained(base, adapter_path)
    return model, processor
