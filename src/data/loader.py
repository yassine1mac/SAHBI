"""Dataset loader for SAHBI.

Loads each Darija speech dataset listed in the config from the HuggingFace
Hub, normalizes their schemas to ``(audio, sentence)``, and concatenates them
into a single training corpus. The text column varies between datasets, so
this module auto-detects which one to use from a candidate list.
"""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional

from datasets import (
    Audio,
    Dataset,
    DatasetDict,
    concatenate_datasets,
    load_dataset,
)
from huggingface_hub import HfFolder

logger = logging.getLogger(__name__)


def detect_text_column(dataset: Dataset, candidates: Iterable[str]) -> str:
    """Return the first column name from ``candidates`` present in ``dataset``.

    Raises ``ValueError`` if none of the candidates exist.
    """
    columns = set(dataset.column_names)
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(
        f"None of the candidate text columns {list(candidates)} were found "
        f"in dataset columns {sorted(columns)}"
    )


def _normalize_single_dataset(
    dataset: Dataset,
    audio_column: str,
    text_candidates: Iterable[str],
    sampling_rate: int,
) -> Dataset:
    """Cast a dataset to a uniform ``(audio, sentence)`` schema at ``sampling_rate``."""
    if audio_column not in dataset.column_names:
        raise ValueError(
            f"Audio column '{audio_column}' not found. "
            f"Available: {dataset.column_names}"
        )

    text_col = detect_text_column(dataset, text_candidates)

    keep = {audio_column, text_col}
    drop = [c for c in dataset.column_names if c not in keep]
    if drop:
        dataset = dataset.remove_columns(drop)

    if text_col != "sentence":
        dataset = dataset.rename_column(text_col, "sentence")
    if audio_column != "audio":
        dataset = dataset.rename_column(audio_column, "audio")

    dataset = dataset.cast_column("audio", Audio(sampling_rate=sampling_rate))
    return dataset


def load_and_concatenate_datasets(
    dataset_specs: List[dict],
    text_candidates: Iterable[str],
    audio_column: str = "audio",
    sampling_rate: int = 16000,
    test_size: float = 0.1,
    shuffle_seed: int = 42,
    cache_dir: Optional[str] = None,
) -> DatasetDict:
    """Load every dataset in ``dataset_specs`` and return a 90/10 train/test split.

    Each entry in ``dataset_specs`` must be a dict with at least ``name`` and
    optionally ``split`` (defaults to ``train``) and ``config``.
    """
    token = HfFolder.get_token()
    if not token:
        raise EnvironmentError(
            "No HuggingFace token found. Some datasets (e.g. atlasia/DODa-audio-dataset) "
            "are gated and require authentication.\n"
            "  1. Run: huggingface-cli login\n"
            "  2. Or set the HF_TOKEN environment variable.\n"
            "  3. Make sure you have accepted the dataset terms on the HF Hub."
        )
    logger.info("HF token found: %s...", token[:10])

    parts: List[Dataset] = []
    for spec in dataset_specs:
        name = spec["name"]
        split = spec.get("split", "train")
        config = spec.get("config")

        ds = load_dataset(name, config, split=split, cache_dir=cache_dir, token=True)
        ds = _normalize_single_dataset(
            ds,
            audio_column=audio_column,
            text_candidates=text_candidates,
            sampling_rate=sampling_rate,
        )
        parts.append(ds)

    merged = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
    merged = merged.shuffle(seed=shuffle_seed)

    split = merged.train_test_split(test_size=test_size, seed=shuffle_seed)
    return DatasetDict(train=split["train"], test=split["test"])
