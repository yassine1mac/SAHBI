"""Inference helpers for SAHBI.

Loads either a merged Whisper checkpoint (pushed to the Hub) or a base
model + LoRA adapter, and runs transcription on a file path or a raw audio
array. Always resamples to 16 kHz to match the training regime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch

from ..model.whisper_lora import load_peft_model


@dataclass
class SahbiTranscriber:
    model: torch.nn.Module
    processor: object
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    language: str = "arabic"
    task: str = "transcribe"
    sampling_rate: int = 16000

    def __post_init__(self) -> None:
        self.model.to(self.device)
        self.model.eval()
        self._forced_ids = self.processor.get_decoder_prompt_ids(
            language=self.language, task=self.task
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str,
        base_model: Optional[str] = None,
        language: str = "arabic",
        task: str = "transcribe",
    ) -> "SahbiTranscriber":
        """Load a merged model from the Hub or a base+adapter pair."""
        if base_model:
            model, processor = load_peft_model(
                base_model=base_model,
                adapter_path=model_id_or_path,
                language=language,
                task=task,
            )
        else:
            from transformers import (
                WhisperForConditionalGeneration,
                WhisperProcessor,
            )

            processor = WhisperProcessor.from_pretrained(
                model_id_or_path, language=language, task=task
            )
            model = WhisperForConditionalGeneration.from_pretrained(
                model_id_or_path
            )
            model.config.forced_decoder_ids = None

        return cls(model=model, processor=processor, language=language, task=task)

    @torch.inference_mode()
    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        sampling_rate: Optional[int] = None,
    ) -> str:
        """Transcribe a file path or a raw mono waveform."""
        if isinstance(audio, str):
            import librosa

            array, sr = librosa.load(audio, sr=self.sampling_rate, mono=True)
        else:
            array = np.asarray(audio, dtype=np.float32)
            sr = sampling_rate or self.sampling_rate
            if sr != self.sampling_rate:
                import librosa

                array = librosa.resample(
                    array, orig_sr=sr, target_sr=self.sampling_rate
                )

        inputs = self.processor.feature_extractor(
            array, sampling_rate=self.sampling_rate, return_tensors="pt"
        )
        input_features = inputs.input_features.to(self.device)

        generated_ids = self.model.generate(
            input_features=input_features,
            forced_decoder_ids=self._forced_ids,
            max_new_tokens=225,
        )
        text = self.processor.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return text.strip()


def transcribe_file(
    audio_path: str,
    model_id_or_path: str,
    base_model: Optional[str] = None,
) -> str:
    """One-shot helper: build a transcriber and return the text for ``audio_path``."""
    transcriber = SahbiTranscriber.from_pretrained(
        model_id_or_path=model_id_or_path, base_model=base_model
    )
    return transcriber.transcribe(audio_path)
