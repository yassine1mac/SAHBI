"""Padding collator for Whisper sequence-to-sequence training.

Whisper expects log-mel ``input_features`` (already a fixed shape after the
feature extractor) and variable-length ``labels``. The collator pads each
side independently and replaces label padding with ``-100`` so that the loss
ignores it. The leading decoder ``bos`` token is also stripped, since the
model adds it back during forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # If a decoder bos was prepended by the tokenizer, drop it; the model
        # will prepend it itself during training.
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch
