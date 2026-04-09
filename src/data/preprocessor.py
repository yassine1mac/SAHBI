"""Audio + text preprocessing for SAHBI.

Wraps a HuggingFace ``WhisperProcessor`` so that ``dataset.map`` can convert a
raw ``(audio, sentence)`` example into ``(input_features, labels)`` ready for
the model. Also exposes a small text-cleaning helper used both at training
and inference time.
"""

from __future__ import annotations

import re
from typing import Callable, Dict

from transformers import WhisperProcessor

_ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\uFEFF]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Strip, normalize whitespace, and remove zero-width / bidi marks."""
    if text is None:
        return ""
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def build_preprocessor(
    processor: WhisperProcessor,
    sampling_rate: int = 16000,
) -> Callable[[Dict], Dict]:
    """Return a function suitable for ``Dataset.map`` that produces model inputs."""

    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    def _prepare(example: Dict) -> Dict:
        audio = example["audio"]
        features = feature_extractor(
            audio["array"],
            sampling_rate=audio.get("sampling_rate", sampling_rate),
        )
        sentence = clean_text(example.get("sentence", ""))
        labels = tokenizer(sentence).input_ids
        return {
            "input_features": features.input_features[0],
            "labels": labels,
            "input_length": len(audio["array"]) / audio.get("sampling_rate", sampling_rate),
        }

    return _prepare
