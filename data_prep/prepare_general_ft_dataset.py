#!/usr/bin/env python
# coding: utf-8
"""
Prepare the size-matched LibriSpeech control dataset.

Goal
----
Create a general-English Whisper training control matched to the medical English
Stage-1 data size while keeping training/validation speakers disjoint.

Defaults (matched to the current medical English split):
  train = 997 utterances
  val   = 136 utterances
  test  = 104 utterances (bookkeeping/sanity only; not used for drift)

Source:
  openslr/librispeech_asr, config="clean"
  train source = train.100
  test source  = test

Outputs under ASR_BASE_DIR by default:
  processed_general_train_dataset/
  processed_general_validate_dataset/
  processed_general_test_dataset/
  general_control_dataset_manifest.json

Run once with network access, before any offline training job:
  python -m data_prep.prepare_general_ft_dataset

Useful env vars:
  ASR_BASE_DIR
  WHISPER_BASE_MODEL_ID
  GENERAL_FT_DATASET_ID            default openslr/librispeech_asr
  GENERAL_FT_CONFIG                default clean
  GENERAL_FT_TRAIN_SPLIT           default train.100
  GENERAL_FT_TEST_SPLIT            default test
  GENERAL_FT_TRAIN_N               default 997
  GENERAL_FT_VAL_N                 default 136
  GENERAL_FT_TEST_N                default 104
  GENERAL_FT_SEED                  default 42
  GENERAL_FT_FORCE                 default 0
  GENERAL_FT_PROCESSED_TRAIN_DIR
  GENERAL_FT_PROCESSED_VAL_DIR
  GENERAL_FT_PROCESSED_TEST_DIR
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset, load_from_disk
from transformers import WhisperFeatureExtractor, WhisperProcessor

# Data and outputs default to <repo>/workspace, which Git ignores (override with ASR_BASE_DIR).
_WORKSPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _WORKSPACE))

DATASET_ID = os.environ.get("GENERAL_FT_DATASET_ID", "openslr/librispeech_asr").strip()
DATASET_CONFIG = os.environ.get("GENERAL_FT_CONFIG", "clean").strip()
TRAIN_SPLIT = os.environ.get("GENERAL_FT_TRAIN_SPLIT", "train.100").strip()
TEST_SPLIT = os.environ.get("GENERAL_FT_TEST_SPLIT", "test").strip()

TRAIN_N = int(os.environ.get("GENERAL_FT_TRAIN_N", "997"))
VAL_N = int(os.environ.get("GENERAL_FT_VAL_N", "136"))
TEST_N = int(os.environ.get("GENERAL_FT_TEST_N", "104"))
SEED = int(os.environ.get("GENERAL_FT_SEED", "42"))
FORCE = os.environ.get("GENERAL_FT_FORCE", "0").strip() == "1"
MODEL_ID = os.environ.get("WHISPER_BASE_MODEL_ID", "openai/whisper-small").strip()

TRAIN_OUT = os.environ.get(
    "GENERAL_FT_PROCESSED_TRAIN_DIR",
    os.path.join(BASE, "processed_general_train_dataset"),
)
VAL_OUT = os.environ.get(
    "GENERAL_FT_PROCESSED_VAL_DIR",
    os.path.join(BASE, "processed_general_validate_dataset"),
)
TEST_OUT = os.environ.get(
    "GENERAL_FT_PROCESSED_TEST_DIR",
    os.path.join(BASE, "processed_general_test_dataset"),
)
MANIFEST_OUT = os.environ.get(
    "GENERAL_FT_MANIFEST",
    os.path.join(BASE, "general_control_dataset_manifest.json"),
)

_LOCAL_ONLY = (
    os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
    or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() == "1"
)


def _pretrained_kw() -> dict[str, bool]:
    return {"local_files_only": True} if _LOCAL_ONLY else {}


def _speaker_disjoint_exact_split(ds: Dataset, train_n: int, val_n: int, seed: int):
    """Return exact-size train/val subsets with disjoint speaker_id sets."""
    if "speaker_id" not in ds.column_names:
        raise ValueError("LibriSpeech source is missing speaker_id; cannot enforce speaker-disjoint split.")

    by_speaker: dict[str, list[int]] = defaultdict(list)
    for idx, spk in enumerate(ds["speaker_id"]):
        by_speaker[str(spk)].append(idx)

    speakers = list(by_speaker)
    rng = random.Random(seed)
    rng.shuffle(speakers)

    # Allocate whole speakers to validation until the pool is large enough.
    val_speakers: list[str] = []
    val_pool: list[int] = []
    train_pool: list[int] = []

    for spk in speakers:
        if len(val_pool) < val_n:
            val_speakers.append(spk)
            val_pool.extend(by_speaker[spk])
        else:
            train_pool.extend(by_speaker[spk])

    if len(val_pool) < val_n:
        raise RuntimeError(f"Could not collect {val_n} validation utterances from speaker groups.")
    if len(train_pool) < train_n:
        raise RuntimeError(
            f"Only {len(train_pool)} utterances remain for training after speaker-disjoint val allocation; "
            f"need {train_n}."
        )

    rng.shuffle(val_pool)
    rng.shuffle(train_pool)
    val_idx = val_pool[:val_n]
    train_idx = train_pool[:train_n]

    train_ds = ds.select(train_idx)
    val_ds = ds.select(val_idx)

    tr_spk = {str(x) for x in train_ds["speaker_id"]}
    va_spk = {str(x) for x in val_ds["speaker_id"]}
    overlap = sorted(tr_spk & va_spk)
    if overlap:
        raise AssertionError(f"Speaker leakage in general control split: {overlap[:10]}")

    return train_ds, val_ds, tr_spk, va_spk


def _sample_exact(ds: Dataset, n: int, seed: int) -> Dataset:
    if len(ds) < n:
        raise ValueError(f"Requested {n} rows but source split has only {len(ds)}.")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=n, replace=False).tolist()
    return ds.select(idx)


def _prepare_whisper_dataset(ds: Dataset, feature_extractor, processor) -> Dataset:
    """Convert raw LibriSpeech rows to the same core schema used by Whisper training."""
    keep_cols = {"text", "file", "id", "speaker_id", "chapter_id", "audio"}
    remove_cols = [c for c in ds.column_names if c not in keep_cols]
    if remove_cols:
        ds = ds.remove_columns(remove_cols)

    def convert(example):
        audio = example["audio"]
        arr = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio["sampling_rate"])
        feats = feature_extractor(arr, sampling_rate=sr).input_features[0]
        labels = processor.tokenizer(str(example["text"])).input_ids
        return {
            "input_features": feats,
            "labels": labels,
            "file_name": str(example.get("file", example.get("id", ""))),
        }

    # Keep text / speaker metadata for auditability and 2.1 lexicon mining.
    ds = ds.map(
        convert,
        desc="Whisper feature extraction",
        writer_batch_size=16,
    )
    if "audio" in ds.column_names:
        ds = ds.remove_columns(["audio"])
    return ds


def _existing_outputs_are_valid() -> bool:
    if not all(os.path.isdir(p) for p in (TRAIN_OUT, VAL_OUT, TEST_OUT)):
        return False
    try:
        tr = load_from_disk(TRAIN_OUT)
        va = load_from_disk(VAL_OUT)
        te = load_from_disk(TEST_OUT)
    except Exception:
        return False
    return len(tr) == TRAIN_N and len(va) == VAL_N and len(te) == TEST_N


def main() -> None:
    os.makedirs(BASE, exist_ok=True)

    if not FORCE and _existing_outputs_are_valid():
        print("General-control processed datasets already exist with the requested sizes.")
        print(f"  train={TRAIN_OUT} ({TRAIN_N})")
        print(f"  val  ={VAL_OUT} ({VAL_N})")
        print(f"  test ={TEST_OUT} ({TEST_N})")
        return

    print("Preparing general-English control dataset")
    print(f"  dataset={DATASET_ID} config={DATASET_CONFIG}")
    print(f"  source train split={TRAIN_SPLIT}; test split={TEST_SPLIT}")
    print(f"  target sizes: train={TRAIN_N}, val={VAL_N}, test={TEST_N}; seed={SEED}")
    print(f"  Whisper processor={MODEL_ID}")

    # Current HF LibriSpeech exposes config=clean with train.100 / train.360,
    # validation, and test splits. Older project environments used flattened
    # names such as train.clean.100 / test.clean, so keep a compatibility fallback.
    def load_ls(split_name: str):
        try:
            return load_dataset(
                DATASET_ID, DATASET_CONFIG, split=split_name, trust_remote_code=True
            )
        except Exception as current_err:
            legacy_map = {
                "train.100": "train.clean.100",
                "train.360": "train.clean.360",
                "validation": "validation.clean",
                "test": "test.clean",
            }
            legacy_split = legacy_map.get(split_name, split_name)
            legacy_id = "librispeech_asr" if DATASET_ID == "openslr/librispeech_asr" else DATASET_ID
            print(
                f"Current LibriSpeech interface failed ({current_err}); "
                f"trying legacy dataset={legacy_id}, split={legacy_split}."
            )
            return load_dataset(legacy_id, split=legacy_split, trust_remote_code=True)

    train_source = load_ls(TRAIN_SPLIT)
    test_source = load_ls(TEST_SPLIT)

    train_raw, val_raw, tr_spk, va_spk = _speaker_disjoint_exact_split(
        train_source, TRAIN_N, VAL_N, SEED
    )
    test_raw = _sample_exact(test_source, TEST_N, SEED + 1)

    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID, **_pretrained_kw())
    processor = WhisperProcessor.from_pretrained(
        MODEL_ID, task="transcribe", language="english", **_pretrained_kw()
    )

    train_proc = _prepare_whisper_dataset(train_raw, feature_extractor, processor)
    val_proc = _prepare_whisper_dataset(val_raw, feature_extractor, processor)
    test_proc = _prepare_whisper_dataset(test_raw, feature_extractor, processor)

    for out in (TRAIN_OUT, VAL_OUT, TEST_OUT):
        if os.path.isdir(out) and FORCE:
            import shutil
            shutil.rmtree(out)

    train_proc.save_to_disk(TRAIN_OUT)
    val_proc.save_to_disk(VAL_OUT)
    test_proc.save_to_disk(TEST_OUT)

    manifest = {
        "experiment": "general-domain control",
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "train_source_split": TRAIN_SPLIT,
        "test_source_split": TEST_SPLIT,
        "seed": SEED,
        "whisper_base_model_id": MODEL_ID,
        "target_counts": {"train": TRAIN_N, "validation": VAL_N, "test": TEST_N},
        "actual_counts": {
            "train": len(train_proc),
            "validation": len(val_proc),
            "test": len(test_proc),
        },
        "train_unique_speakers": len(tr_spk),
        "validation_unique_speakers": len(va_spk),
        "train_validation_speaker_overlap": sorted(tr_spk & va_spk),
        "outputs": {"train": TRAIN_OUT, "validation": VAL_OUT, "test": TEST_OUT},
    }
    Path(MANIFEST_OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_OUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("Done.")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
