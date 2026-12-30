#!/usr/bin/env python
# coding: utf-8
"""
German transcript prep: one recording session for training, a second session split into
file-disjoint validation and test sets, CSV artifacts under ASR_BASE_DIR, and processed
Whisper datasets.

The German corpus is not public. Set GERMAN_TRAIN_SESSION and GERMAN_HELDOUT_SESSION to
the names of your own <session>.csv transcripts and matching audio folders.
"""
from __future__ import annotations

import os

import pandas as pd
from datasets import Audio, Dataset
from sklearn.model_selection import GroupShuffleSplit
from transformers import WhisperFeatureExtractor, WhisperProcessor
from data_prep.english_data_prep import dataset_from_pandas_for_audio_paths


TRAIN_SESSION = os.environ.get("GERMAN_TRAIN_SESSION", "session_train")
HELDOUT_SESSION = os.environ.get("GERMAN_HELDOUT_SESSION", "session_heldout")


def ensure_wav(filename: str) -> str:
    """Return basename with a .wav suffix when the extension is missing."""
    s = str(filename).strip()
    if s.lower().endswith(".wav"):
        return s
    return f"{s}.wav"


def load_german_session_csv(csv_path: str, group_id: str, audio_dir: str) -> pd.DataFrame:
    """Load one session transcript CSV and attach group_id plus resolved audio_path rows."""
    encodings = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
    df = None
    last_err: UnicodeDecodeError | None = None
    for enc in encodings:
        try:
            df = pd.read_csv(csv_path, sep=";", encoding=enc)
            break
        except UnicodeDecodeError as e:
            last_err = e
    if df is None:
        # Surface the final decode error with the file path context
        raise UnicodeDecodeError(
            last_err.encoding if last_err else "utf-8",
            last_err.object if last_err else b"",
            last_err.start if last_err else 0,
            last_err.end if last_err else 1,
            f"{last_err.reason if last_err else 'decode failed'} while reading {csv_path}",
        )
    df.columns = [str(c).strip() for c in df.columns]
    rename = {}
    if "Filename" in df.columns:
        rename["Filename"] = "file_name"
    if "Text" in df.columns:
        rename["Text"] = "text"
    if rename:
        df = df.rename(columns=rename)
    if "file_name" not in df.columns or "text" not in df.columns:
        raise ValueError(f"Expected file_name and text columns in {csv_path}, got {list(df.columns)}")
    df = df.dropna(subset=["file_name", "text"])
    df["file_name"] = df["file_name"].astype(str).map(ensure_wav)
    df["group_id"] = group_id
    df["audio_path"] = df["file_name"].apply(lambda fn: os.path.join(audio_dir, group_id, fn))
    return df


def load_and_combine_german(
    transcript_dir: str,
    audio_dir: str,
    sessions: tuple[str, ...] = (TRAIN_SESSION, HELDOUT_SESSION),
) -> pd.DataFrame:
    """Load all available session CSVs under transcript_dir and concatenate into one frame."""
    parts: list[pd.DataFrame] = []
    for sid in sessions:
        path = os.path.join(transcript_dir, f"{sid}.csv")
        if not os.path.isfile(path):
            continue
        parts.append(load_german_session_csv(path, sid, audio_dir))
    if not parts:
        raise FileNotFoundError(f"No session CSVs found under {transcript_dir}")
    return pd.concat(parts, ignore_index=True)


def split_heldout_val_test_by_group(
    df: pd.DataFrame,
    group_col: str = "file_name",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """50/50 group-disjoint split (e.g. all held-out rows into validate vs test by file)."""
    groups = df[group_col].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    a_idx, b_idx = next(gss.split(df, groups=groups))
    return df.iloc[a_idx].reset_index(drop=True), df.iloc[b_idx].reset_index(drop=True)


def filter_existing_audio(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows whose audio_path exists on disk (no-op if column missing or empty)."""
    if df.empty or "audio_path" not in df.columns:
        return df
    return df[df["audio_path"].apply(os.path.exists)].reset_index(drop=True)


def german_output_columns(df: pd.DataFrame) -> list[str]:
    """Column order for German split CSVs, including Phase_Label when present."""
    cols = ["audio_path", "text", "file_name", "group_id"]
    if "Phase_Label" in df.columns:
        cols.append("Phase_Label")
    return [c for c in cols if c in df.columns]


def build_german_train_validate_test(
    german_df: pd.DataFrame,
    train_groups: tuple[str, ...] = (TRAIN_SESSION,),
    heldout_groups: tuple[str, ...] = (HELDOUT_SESSION,),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split combined German rows into train (train_groups) and file-disjoint val/test on heldout_groups."""
    train_df = german_df[german_df["group_id"].isin(train_groups)].copy()
    held = german_df[german_df["group_id"].isin(heldout_groups)].copy()
    if train_df.empty:
        raise ValueError("German train split is empty (check train_groups).")
    if held.empty:
        raise ValueError("German held-out split is empty (check heldout_groups / CSV paths).")
    validate_df, test_df = split_heldout_val_test_by_group(held, group_col="file_name", seed=seed)
    train_df = train_df.reset_index(drop=True)
    return train_df, validate_df, test_df


def save_german_split_csvs(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
    asr_base: str,
) -> tuple[str, str, str]:
    """Write german_{train,validate,test}_df.csv under asr_base; return the three paths."""
    paths = (
        os.path.join(asr_base, "german_train_df.csv"),
        os.path.join(asr_base, "german_validate_df.csv"),
        os.path.join(asr_base, "german_test_df.csv"),
    )
    for df, path in zip((train_df, validate_df, test_df), paths):
        df[german_output_columns(df)].to_csv(path, index=False)
    return paths


def build_processed_german_datasets(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_extractor: WhisperFeatureExtractor,
    processor: WhisperProcessor,
    sampling_rate: int = 16000,
) -> tuple[Dataset, Dataset, Dataset]:
    """Build train/val/test HuggingFace datasets with log-mel input_features and tokenizer labels."""

    def prepare_audio(example):
        """Compute log-mel input_features from the decoded audio column."""
        audio = example["audio"]
        example["input_features"] = feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        return example

    def tokenize_text(example):
        """Tokenize reference text into label ids for Whisper training."""
        example["labels"] = processor.tokenizer(example["text"], return_tensors="pt").input_ids[0]
        return example

    results: list[Dataset] = []
    for frame in (train_df, validate_df, test_df):
        f = filter_existing_audio(frame.copy())
        pdf = f[german_output_columns(f)]
        pdf = pdf.rename(columns={"audio_path": "audio"})
        ds = dataset_from_pandas_for_audio_paths(pdf, sampling_rate=sampling_rate)
        ds = ds.map(prepare_audio, remove_columns=["audio"])
        ds = ds.map(tokenize_text)
        results.append(ds)
    return results[0], results[1], results[2]


def group_overlap_report(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """Summarize group_id overlap across splits for leakage checks (empty if group_id absent)."""
    if "group_id" not in train_df.columns:
        return {"group_id_available": False}

    def ids(x):
        """Return unique non-null group_id strings for one split."""
        return set(x["group_id"].dropna().astype(str).unique())

    tr, va, te = ids(train_df), ids(validate_df), ids(test_df)
    return {
        "group_id_available": True,
        "n_unique_train": len(tr),
        "n_unique_validate": len(va),
        "n_unique_test": len(te),
        "overlap_train_validate": sorted(tr & va),
        "overlap_train_test": sorted(tr & te),
        "overlap_validate_test": sorted(va & te),
    }
