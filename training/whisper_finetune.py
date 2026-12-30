#!/usr/bin/env python
# coding: utf-8
"""
English medical Whisper fine-tuning + dataset prep.
Paths and regeneration are controlled via environment variables.
"""
import glob
import os
import sys

import jiwer
import pandas as pd
import torch
from datasets import load_from_disk
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from data_prep.english_data_prep import (
    build_combined_mapped_frame,
    build_english_eval_manifest,
    build_processed_whisper_datasets,
    filter_existing_audio,
    load_or_prepare_cleaned_overview,
    map_and_validate_audio_paths_v2,
    remap_audio_paths,
    split_english_redistribute,
    trim_redistributed_columns,
)

# Data and outputs default to <repo>/workspace, which Git ignores (override with ASR_BASE_DIR).
_WORKSPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
_DEFAULT_ASR_BASE = _WORKSPACE
_DEFAULT_KAGGLE_ROOT = os.path.join(
    _DEFAULT_ASR_BASE,
    "kaggle_english_medical_speech_data",
    "medical_speech_transcription_intent",
)
_DEFAULT_GERMAN_RAW = os.path.join(_DEFAULT_ASR_BASE, "german_dataset")

BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _DEFAULT_ASR_BASE))
os.makedirs(BASE, exist_ok=True)

REGEN_ENGLISH = os.environ.get("REGENERATE_ENGLISH_PIPE", "0").strip() == "1"
REGEN_PROCESSED = os.environ.get("REGENERATE_PROCESSED_ONLY", "0").strip() == "1"
PREFIX_FROM = os.environ.get("AUDIO_PATH_PREFIX_FROM", "").strip()
PREFIX_TO = os.environ.get("AUDIO_PATH_PREFIX_TO", "").strip()
SKIP_TRAIN = os.environ.get("SKIP_ENGLISH_TRAINING", "0").strip() == "1"
TRAIN_FROM_BASE = os.environ.get("TRAIN_ENGLISH_FROM_BASE", "1").strip() == "1"

MODEL_ID = os.environ.get("WHISPER_BASE_MODEL_ID", "openai/whisper-small").strip()
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1" or os.environ.get(
    "TRANSFORMERS_OFFLINE", ""
).strip() == "1"

def _pretrained_kw():
    """Return kwargs for Hugging Face from_pretrained when running without Hub network access."""
    return {"local_files_only": True} if _LOCAL_ONLY else {}

base_dir = os.environ.get("KAGGLE_MEDICAL_DATA_ROOT", "").strip() or _DEFAULT_KAGGLE_ROOT

_LOG_DIR = os.path.join(BASE, "logs")
os.makedirs(_LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(_LOG_DIR, "progress.log")
RESULT_FILE = os.path.join(_LOG_DIR, "final_results.log")
MANIFEST_FILE = os.environ.get("ENGLISH_EVAL_MANIFEST", os.path.join(BASE, "english_eval_manifest.csv"))


def p(*parts):
    """Join path segments under ASR_BASE_DIR (project root)."""
    return os.path.join(BASE, *parts)


def log_message(message):
    """Print a line and append it to the pipeline progress log under ASR_BASE_DIR."""
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(message + "\n")


log_message("Starting English Whisper pipeline ...")
log_message(f"ASR_BASE_DIR={BASE}")
log_message(f"KAGGLE_MEDICAL_DATA_ROOT={base_dir}")
log_message(f"(Default raw German folder for German prep, not read by this script: {_DEFAULT_GERMAN_RAW})")
log_message(f"REGENERATE_ENGLISH_PIPE={REGEN_ENGLISH} REGENERATE_PROCESSED_ONLY={REGEN_PROCESSED}")
log_message(f"TRAIN_ENGLISH_FROM_BASE={int(TRAIN_FROM_BASE)}")
log_message(
    "Artifact policy: reuse redistributed CSVs, manifest, and processed_* on disk unless "
    "REGENERATE_ENGLISH_PIPE=1 (rebuild CSV chain + redistributed + manifest + processed), "
    "REGENERATE_PROCESSED_ONLY=1 (rebuild processed_* only), or files are missing. "
    "This script is the GPU training entrypoint and prepares any missing data."
)

csv_path = os.path.join(base_dir, "overview-of-recordings.csv")
cleaned_csv_path = p("cleaned_overview_of_recordings.csv")
df = load_or_prepare_cleaned_overview(csv_path, cleaned_csv_path, force_regen=REGEN_ENGLISH)

train_path = p("train_df.csv")
validate_path = p("validate_df.csv")
test_path = p("test_df.csv")

if REGEN_ENGLISH or not (
    os.path.exists(train_path) and os.path.exists(validate_path) and os.path.exists(test_path)
):
    log_message("Mapping and validating audio paths from Kaggle root...")
    train_df, validate_df, test_df = map_and_validate_audio_paths_v2(base_dir, df, log_dir=BASE)
    train_df.to_csv(train_path, index=False)
    validate_df.to_csv(validate_path, index=False)
    test_df.to_csv(test_path, index=False)
else:
    log_message("Loading train/validate/test CSV from disk...")
    train_df = pd.read_csv(train_path)
    validate_df = pd.read_csv(validate_path)
    test_df = pd.read_csv(test_path)
    train_df = remap_audio_paths(train_df, PREFIX_FROM, PREFIX_TO)
    validate_df = remap_audio_paths(validate_df, PREFIX_FROM, PREFIX_TO)
    test_df = remap_audio_paths(test_df, PREFIX_FROM, PREFIX_TO)

redistributed_train_path = p("redistributed_train_df.csv")
redistributed_validate_path = p("redistributed_validate_df.csv")
redistributed_test_path = p("redistributed_test_df.csv")

if REGEN_ENGLISH or not (
    os.path.exists(redistributed_train_path)
    and os.path.exists(redistributed_validate_path)
    and os.path.exists(redistributed_test_path)
):
    combined_df = build_combined_mapped_frame(train_df, validate_df, test_df)
    if len(combined_df) < len(pd.concat([train_df, validate_df, test_df], ignore_index=True)):
        log_message("Note: combined frame dropped duplicate file_name rows or missing audio.")
    log_message("Redistributing combined data (speaker-disjoint when speaker_id is available)...")
    train_df, validate_df, test_df = split_english_redistribute(combined_df, seed=42, log_fn=log_message)
    train_df = trim_redistributed_columns(train_df)
    validate_df = trim_redistributed_columns(validate_df)
    test_df = trim_redistributed_columns(test_df)
    train_df.to_csv(redistributed_train_path, index=False)
    validate_df.to_csv(redistributed_validate_path, index=False)
    test_df.to_csv(redistributed_test_path, index=False)
else:
    log_message("Loading redistributed CSVs...")
    train_df = trim_redistributed_columns(
        remap_audio_paths(pd.read_csv(redistributed_train_path), PREFIX_FROM, PREFIX_TO)
    )
    validate_df = trim_redistributed_columns(
        remap_audio_paths(pd.read_csv(redistributed_validate_path), PREFIX_FROM, PREFIX_TO)
    )
    test_df = trim_redistributed_columns(
        remap_audio_paths(pd.read_csv(redistributed_test_path), PREFIX_FROM, PREFIX_TO)
    )

train_df = filter_existing_audio(train_df)
validate_df = filter_existing_audio(validate_df)
test_df = filter_existing_audio(test_df)

if REGEN_ENGLISH or not os.path.isfile(MANIFEST_FILE):
    manifest_df = build_english_eval_manifest(train_df, validate_df, test_df)
    manifest_df.to_csv(MANIFEST_FILE, index=False)
    log_message(f"Wrote English eval manifest: {MANIFEST_FILE} ({len(manifest_df)} rows)")
else:
    log_message(f"Using existing English eval manifest: {MANIFEST_FILE}")

train_processed_path = os.environ.get("PROCESSED_TRAIN_DIR", "").strip() or p("processed_train_dataset")
validate_processed_path = os.environ.get("PROCESSED_VAL_DIR", "").strip() or p("processed_validate_dataset")
test_processed_path = os.environ.get("PROCESSED_TEST_DIR", "").strip() or p("processed_test_dataset")

proc_exist = (
    os.path.exists(train_processed_path)
    and os.path.exists(validate_processed_path)
    and os.path.exists(test_processed_path)
)

if REGEN_PROCESSED or REGEN_ENGLISH or not proc_exist:
    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID, **_pretrained_kw())
    processor = WhisperProcessor.from_pretrained(
        MODEL_ID, task="transcribe", language="en", **_pretrained_kw()
    )
    log_message("Building HuggingFace processed datasets (log-mel + labels)...")
    train_dataset, validate_dataset, test_dataset = build_processed_whisper_datasets(
        train_df,
        validate_df,
        test_df,
        feature_extractor,
        processor,
    )
    train_dataset.save_to_disk(train_processed_path)
    validate_dataset.save_to_disk(validate_processed_path)
    test_dataset.save_to_disk(test_processed_path)
else:
    log_message("Loading processed datasets from disk...")
    train_dataset = load_from_disk(train_processed_path)
    validate_dataset = load_from_disk(validate_processed_path)
    test_dataset = load_from_disk(test_processed_path)

log_message(
    f"Processed: train={len(train_dataset)} val={len(validate_dataset)} test={len(test_dataset)}"
)

if SKIP_TRAIN:
    log_message("SKIP_ENGLISH_TRAINING=1 — stopping after dataset preparation.")
    sys.exit(0)


class DataCollatorWhisper:
    """Pad log-mel inputs and token labels into a batch dict for Whisper Seq2Seq training."""

    def __init__(self, proc):
        """Store the WhisperProcessor used for feature extraction and tokenizer padding."""
        self.processor = proc

    def __call__(self, features):
        """Collate a list of dataset rows into padded tensors with masked label padding."""
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        # Cast to model dtype when bf16 training is active
        if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1":
            batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

_model_tag = MODEL_ID.rsplit("/", 1)[-1] if "/" in MODEL_ID else os.path.basename(MODEL_ID)
output_dir = os.environ.get("WHISPER_OUTPUT_DIR", "").strip() or p(f"whisper-finetuned-{_model_tag}")
resume_env = os.environ.get("WHISPER_RESUME_CHECKPOINT", "").strip()
if TRAIN_FROM_BASE:
    latest_checkpoint = None
    log_message(f"TRAIN_ENGLISH_FROM_BASE=1 — starting model weights from {MODEL_ID} (no checkpoint resume).")
elif resume_env and os.path.isdir(resume_env):
    latest_checkpoint = resume_env
else:
    cps = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")))
    latest_checkpoint = cps[-1] if cps else None

model_source = latest_checkpoint or MODEL_ID
_dtype = torch.bfloat16 if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1" else torch.float32
model = WhisperForConditionalGeneration.from_pretrained(model_source, torch_dtype=_dtype, **_pretrained_kw())
processor = WhisperProcessor.from_pretrained(
    model_source, task="transcribe", language="en", **_pretrained_kw()
)

data_collator = DataCollatorWhisper(processor)

if _LOCAL_ONLY:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def compute_metrics(pred):
    """Seq2SeqTrainer callback: decode predictions vs labels and return WER percent."""
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = jiwer.wer(label_str, pred_str)
    return {"wer": 100 * wer}

training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    gradient_checkpointing=True,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,
    weight_decay=0.01,
    max_steps=2000,
    warmup_steps=500,
    eval_strategy="steps",
    eval_steps=200,
    logging_steps=100,
    save_steps=200,
    save_total_limit=int(os.environ.get("WHISPER_SAVE_TOTAL_LIMIT", "3")),
    fp16=os.environ.get("WHISPER_USE_BF16", "0").strip() != "1",
    bf16=os.environ.get("WHISPER_USE_BF16", "0").strip() == "1",
    predict_with_generate=True,
    generation_max_length=225,
    report_to=[],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=False,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validate_dataset,
    data_collator=data_collator,
    processing_class=processor.tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
)

train_resume = None if TRAIN_FROM_BASE else latest_checkpoint
log_message(f"Training; resume_from_checkpoint={train_resume}")
trainer.train(resume_from_checkpoint=train_resume)

log_message(
    "In-training validation WER above is for monitoring only. For paper-style English test WER, run: "
    f"evaluation.evaluate_table1_bootstrap with EN_TEST_PATH={test_processed_path}."
)
with open(RESULT_FILE, "w", encoding="utf-8") as result_file:
    result_file.write(
        "See evaluation/evaluate_table1_bootstrap.py for reported English test WER.\n"
    )
log_message(f"Done. Note: {RESULT_FILE}")
