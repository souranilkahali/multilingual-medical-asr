#!/usr/bin/env python
# coding: utf-8
"""
Shared English Kaggle prep: metadata-preserving clean, path mapping, speaker-disjoint splits,
manifest, and HuggingFace processed dataset construction. Used by training/whisper_finetune.py.
"""
from __future__ import annotations

import os
from typing import Callable

import pandas as pd
from datasets import Audio, Dataset, Features, Value
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def clean_overview_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Keep core Kaggle columns, drop duplicate file_name rows, and require file_name + phrase."""
    keep_cols = ["file_name", "phrase", "speaker_id", "writer_id"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    return (
        df[keep_cols]
        .drop_duplicates(subset="file_name")
        .dropna(subset=["file_name", "phrase"])
        .reset_index(drop=True)
    )


def _cleaned_overview_is_stale(cleaned_df: pd.DataFrame, source_columns: pd.Index) -> bool:
    """True if the cached cleaned CSV is missing columns that exist in the raw overview header."""
    if "speaker_id" in source_columns and "speaker_id" not in cleaned_df.columns:
        return True
    if "writer_id" in source_columns and "writer_id" not in cleaned_df.columns:
        return True
    return False

def dataset_from_pandas_for_audio_paths(
    pdf: pd.DataFrame,
    sampling_rate: int = 16000,
) -> Dataset:
    """Build without Dataset.from_pandas + cast_column(Audio): avoids large_string cast errors."""
    features_dict: dict = {}
    data: dict = {}
    for col in pdf.columns:
        series = pdf[col]
        if col == "audio":
            features_dict[col] = Audio(sampling_rate=sampling_rate)
        elif col == "text":
            features_dict[col] = Value("string")
        else:
            features_dict[col] = Value("string")
        data[col] = series.map(lambda x: "" if pd.isna(x) else str(x)).tolist()
    return Dataset.from_dict(data, features=Features(features_dict))


def load_or_prepare_cleaned_overview(
    source_csv_path: str,
    cleaned_csv_path: str,
    force_regen: bool = False,
) -> pd.DataFrame:
    """Load cached cleaned overview or rebuild from source when missing, stale, or force_regen."""
    source_header = pd.read_csv(source_csv_path, nrows=0).columns
    if os.path.exists(cleaned_csv_path) and not force_regen:
        cleaned = pd.read_csv(cleaned_csv_path)
        if not _cleaned_overview_is_stale(cleaned, source_header):
            return cleaned
    raw = pd.read_csv(source_csv_path)
    out = clean_overview_dataframe(raw)
    os.makedirs(os.path.dirname(cleaned_csv_path) or ".", exist_ok=True)
    out.to_csv(cleaned_csv_path, index=False)
    return out


def remap_audio_paths(
    df: pd.DataFrame | None,
    prefix_from: str,
    prefix_to: str,
) -> pd.DataFrame | None:
    """Rewrite audio_path strings when files moved (PREFIX_FROM -> PREFIX_TO)."""
    if df is None or df.empty or not prefix_from:
        return df
    out = df.copy()
    if "audio_path" in out.columns:
        out["audio_path"] = out["audio_path"].astype(str).str.replace(prefix_from, prefix_to, regex=False)
    return out


def map_and_validate_audio_paths_v2(
    root_dir: str,
    df: pd.DataFrame,
    log_dir: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Map overview rows to train/validate/test folders under root_dir/recordings and log mismatches."""
    splits = ["train", "validate", "test"]
    mapped_data = {s: [] for s in splits}
    missing_in_csv = {s: [] for s in splits}
    missing_in_folders = {s: [] for s in splits}
    log_root = log_dir if log_dir is not None else root_dir
    os.makedirs(log_root, exist_ok=True)

    meta_cols = [c for c in ("speaker_id", "writer_id") if c in df.columns]

    for split in splits:
        folder_path = os.path.join(root_dir, "recordings", split)
        if not os.path.exists(folder_path):
            continue
        actual_files = {f for f in os.listdir(folder_path) if f.endswith(".wav")}
        expected_files = set(df["file_name"].values)
        for file_name in actual_files:
            if file_name in expected_files:
                matched_row = df[df["file_name"] == file_name].iloc[0]
                row = {
                    "audio_path": os.path.join(folder_path, file_name),
                    "file_name": file_name,
                    "phrase": matched_row["phrase"],
                }
                for c in meta_cols:
                    row[c] = matched_row[c]
                mapped_data[split].append(row)
            else:
                missing_in_csv[split].append(file_name)
        missing_in_folders[split] = list(expected_files - actual_files)

    for split in splits:
        if missing_in_csv[split]:
            log_path = os.path.join(log_root, f"missing_in_csv_{split}.log")
            with open(log_path, "w", encoding="utf-8") as log_file:
                log_file.writelines(f"{f}\n" for f in missing_in_csv[split])
        if missing_in_folders[split]:
            log_path = os.path.join(log_root, f"missing_in_folders_{split}.log")
            with open(log_path, "w", encoding="utf-8") as log_file:
                log_file.writelines(f"{f}\n" for f in missing_in_folders[split])

    return (
        pd.DataFrame(mapped_data["train"]),
        pd.DataFrame(mapped_data["validate"]),
        pd.DataFrame(mapped_data["test"]),
    )


def split_by_group(df: pd.DataFrame, group_col: str, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """80/10/10 group-disjoint split using two GroupShuffleSplit stages on group_col."""
    groups = df[group_col].astype(str)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    temp_groups = temp_df[group_col].astype(str)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_groups))
    validate_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    return train_df, validate_df, test_df


def _random_row_split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """80/10/10 row-level random split when no usable speaker grouping is available."""
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=seed)
    validate_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=seed)
    return (
        train_df.reset_index(drop=True),
        validate_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _norm_speaker_value(v) -> str:
    """Normalize speaker_id values to stable string keys (int-like floats -> int strings)."""
    if pd.isna(v):
        return ""
    try:
        fv = float(v)
        if fv == int(fv):
            return str(int(fv))
    except (TypeError, ValueError):
        pass
    return str(v)


def _speaker_group_column(df: pd.DataFrame) -> pd.Series | None:
    """Build a per-row group key series from speaker_id, or None if the column is absent."""
    if "speaker_id" not in df.columns:
        return None
    groups: list[str] = []
    for i, v in enumerate(df["speaker_id"]):
        if pd.isna(v):
            groups.append(f"__missing_{i}")
        else:
            groups.append(_norm_speaker_value(v))
    return pd.Series(groups, index=df.index)


def split_english_redistribute(
    combined_df: pd.DataFrame,
    seed: int = 42,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Redistribute combined mapped rows into speaker-disjoint train/val/test when possible."""
    log = log_fn or (lambda m: None)
    df = combined_df.copy().reset_index(drop=True)
    grp = _speaker_group_column(df)
    if grp is not None and grp.nunique() >= 2:
        work = df.copy()
        work["_group_split"] = grp.values
        train_df, validate_df, test_df = split_by_group(work, "_group_split", seed=seed)
        train_df = train_df.drop(columns=["_group_split"], errors="ignore")
        validate_df = validate_df.drop(columns=["_group_split"], errors="ignore")
        test_df = test_df.drop(columns=["_group_split"], errors="ignore")
        log("English split: speaker-disjoint (GroupShuffleSplit on speaker_id; missing IDs as unique groups).")
        return train_df, validate_df, test_df
    log("English split: no usable speaker_id grouping — row-level random 80/10/10.")
    return _random_row_split(df, seed=seed)


def filter_existing_audio(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows whose audio_path exists on disk (no-op if column missing or empty)."""
    if df.empty or "audio_path" not in df.columns:
        return df
    return df[df["audio_path"].apply(os.path.exists)].reset_index(drop=True)


def redistributed_column_order(df: pd.DataFrame) -> list[str]:
    """Stable column order for redistributed CSVs including optional metadata columns."""
    cols = ["audio_path", "phrase", "file_name"]
    for c in ("speaker_id", "writer_id"):
        if c in df.columns:
            cols.append(c)
    return cols


def trim_redistributed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return df restricted to redistributed_column_order for consistent downstream IO."""
    return df[redistributed_column_order(df)].copy()


def build_combined_mapped_frame(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Concatenate mapped splits, drop missing audio, and dedupe by file_name for redistribution."""
    combined = pd.concat([train_df, validate_df, test_df], ignore_index=True)
    required = {"audio_path", "phrase", "file_name"}
    missing = required - set(combined.columns)
    if missing:
        raise ValueError(f"Missing columns in combined frame: {missing}")
    combined = combined.dropna(subset=list(required)).reset_index(drop=True)
    combined["exists"] = combined["audio_path"].apply(os.path.exists)
    combined = combined[combined["exists"]].drop(columns=["exists"]).reset_index(drop=True)
    combined = combined.drop_duplicates(subset=["file_name"], keep="first").reset_index(drop=True)
    return combined


def build_english_eval_manifest(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build one manifest CSV with audio_path, text (from phrase), split, and optional IDs."""
    parts = []
    for split_name, d in [("train", train_df), ("validate", validate_df), ("test", test_df)]:
        d = filter_existing_audio(d.copy())
        m = d.assign(split=split_name).rename(columns={"phrase": "text"})
        keep = ["audio_path", "text", "split"]
        for c in ("speaker_id", "writer_id"):
            if c in m.columns:
                keep.append(c)
        parts.append(m[keep])
    return pd.concat(parts, ignore_index=True)


def build_processed_whisper_datasets(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_extractor,
    processor,
    sampling_rate: int = 16000,
) -> tuple[Dataset, Dataset, Dataset]:
    """Build train/val/test processed datasets with log-mel features and tokenizer labels."""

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
        f = trim_redistributed_columns(filter_existing_audio(frame))
        pdf = f.rename(columns={"audio_path": "audio", "phrase": "text"})
        ds = dataset_from_pandas_for_audio_paths(pdf, sampling_rate=sampling_rate)
        ds = ds.map(prepare_audio, remove_columns=["audio"])
        ds = ds.map(tokenize_text)
        results.append(ds)
    return results[0], results[1], results[2]


def speaker_id_overlap_report(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """Summarize speaker_id overlap across splits for leakage checks (empty if speaker_id absent)."""
    if "speaker_id" not in train_df.columns:
        return {"speaker_id_available": False}

    def ids(x):
        """Return unique non-null speaker_id strings for one split."""
        return set(x["speaker_id"].dropna().astype(str).unique())
    tr, va, te = ids(train_df), ids(validate_df), ids(test_df)
    return {
        "speaker_id_available": True,
        "n_unique_train": len(tr),
        "n_unique_validate": len(va),
        "n_unique_test": len(te),
        "overlap_train_validate": sorted(tr & va),
        "overlap_train_test": sorted(tr & te),
        "overlap_validate_test": sorted(va & te),
    }
