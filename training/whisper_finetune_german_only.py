#!/usr/bin/env python
# coding: utf-8
"""
German-only Whisper fine-tuning (diagnostic baseline).

This is the German equivalent of the Stage-1 English fine-tune: a single-language
fine-tune from a base Whisper checkpoint on the PoCaP German medical training set,
used as a diagnostic baseline against the two-stage curriculum.

CAVEAT: the German training set is 86 samples from
a single speaker. A German-only fine-tune of any size will overfit quickly
and is NOT a strong competitive baseline — it exists purely as a "how much can
German-only data contribute" diagnostic.

Differences vs. whisper_finetune.py:
  - All English data-preparation steps removed (no Kaggle CSV chain, no
    redistributed splits, no English eval manifest). We consume the already-
    processed German HF datasets on disk:
        processed_german_train_dataset/
        processed_german_validate_dataset/
        processed_german_test_dataset/
    These are built with data_prep/german_data_prep.py
    and are assumed to exist; this script does NOT regenerate them.
  - Processor language pinned to "de" instead of "en".
  - Output dir suffix is "-german-only" so it cannot collide with the existing
    "-multilingual" or "-multilingual-direct" runs.
  - max_steps reduced to 1000 (86 training samples; the 2000 used for English with
    997 samples would massively overtrain).
  - Everything else (effective batch 32, LR 5e-6, fp16, generation_max_length=225,
    EarlyStoppingCallback patience=5, save_steps=200, eval_steps=200) is identical
    to whisper_finetune.py so the comparison is apples-to-apples.

Output directory:
  $ASR_BASE_DIR/<base_tag>-german-only/checkpoint-XXXX
  e.g. workspace/whisper-small-german-only/checkpoint-XXXX
"""
import glob
import json
import os
import sys

import jiwer
import numpy as np
import torch
from datasets import load_from_disk
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

# Data and outputs default to <repo>/workspace, which Git ignores (override with ASR_BASE_DIR).
_WORKSPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
_DEFAULT_ASR_BASE = _WORKSPACE

BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _DEFAULT_ASR_BASE))
os.makedirs(BASE, exist_ok=True)

SKIP_TRAIN = os.environ.get("SKIP_GERMAN_TRAINING", "0").strip() == "1"
TRAIN_FROM_BASE = os.environ.get("TRAIN_GERMAN_FROM_BASE", "1").strip() == "1"

MODEL_ID = os.environ.get("WHISPER_BASE_MODEL_ID", "openai/whisper-small").strip()
_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1" or os.environ.get(
    "TRANSFORMERS_OFFLINE", ""
).strip() == "1"


def _pretrained_kw():
    """Return kwargs for Hugging Face from_pretrained when running without Hub network access."""
    return {"local_files_only": True} if _LOCAL_ONLY else {}


def p(*parts):
    """Join path segments under ASR_BASE_DIR (project root)."""
    return os.path.join(BASE, *parts)


_LOG_DIR = os.path.join(BASE, "logs")
os.makedirs(_LOG_DIR, exist_ok=True)

RUN_TAG = os.environ.get("GERMAN_ONLY_RUN_TAG", "").strip()
if not RUN_TAG:
    _job = os.environ.get("SLURM_JOB_ID", "manual")
    _arr = os.environ.get("SLURM_ARRAY_TASK_ID", "x")
    RUN_TAG = f"german_only_{_job}_{_arr}"

RUN_TAG = "".join(c if c.isalnum() or c in "-_." else "_" for c in RUN_TAG)

LOG_FILE = os.path.join(_LOG_DIR, f"{RUN_TAG}_progress.log")
RESULT_FILE = os.path.join(_LOG_DIR, f"{RUN_TAG}_final_results.log")
SUMMARY_FILE = os.path.join(_LOG_DIR, f"{RUN_TAG}_training_summary.json")


def log_message(message):
    """Print a line and append it to the German-only progress log under ASR_BASE_DIR."""
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(message + "\n")


log_message("Starting German-only Whisper pipeline ...")
log_message(f"ASR_BASE_DIR={BASE}")
log_message(f"WHISPER_BASE_MODEL_ID={MODEL_ID}")
log_message(f"TRAIN_GERMAN_FROM_BASE={int(TRAIN_FROM_BASE)}")
log_message(
    "Artifact policy: this script consumes existing processed_german_{train,validate,test}_dataset "
    "shards from ASR_BASE_DIR (built by data_prep/german_data_prep.py). "
    "It does NOT regenerate them. If a shard is missing, the run aborts."
)

train_processed_path = os.environ.get("PROCESSED_DE_TRAIN_DIR", "").strip() or p("processed_german_train_dataset")
validate_processed_path = os.environ.get("PROCESSED_DE_VAL_DIR", "").strip() or p("processed_german_validate_dataset")
test_processed_path = os.environ.get("PROCESSED_DE_TEST_DIR", "").strip() or p("processed_german_test_dataset")

for label, path in (
    ("German train", train_processed_path),
    ("German val", validate_processed_path),
    ("German test", test_processed_path),
):
    if not os.path.isdir(path):
        log_message(f"ERROR: missing processed German dataset ({label}): {path}")
        sys.exit(1)

log_message("Loading processed German datasets from disk...")
train_dataset = load_from_disk(train_processed_path)
validate_dataset = load_from_disk(validate_processed_path)
test_dataset = load_from_disk(test_processed_path)
log_message(
    f"German processed: train={len(train_dataset)} val={len(validate_dataset)} test={len(test_dataset)}"
)

if SKIP_TRAIN:
    log_message("SKIP_GERMAN_TRAINING=1 — stopping after dataset loading.")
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
output_dir = os.environ.get("WHISPER_OUTPUT_DIR", "").strip() or p(f"whisper-finetuned-{_model_tag}-german-only")
resume_env = os.environ.get("WHISPER_RESUME_CHECKPOINT", "").strip()
if TRAIN_FROM_BASE:
    latest_checkpoint = None
    log_message(f"TRAIN_GERMAN_FROM_BASE=1 — starting model weights from {MODEL_ID} (no checkpoint resume).")
elif resume_env and os.path.isdir(resume_env):
    latest_checkpoint = resume_env
else:
    cps = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")))
    latest_checkpoint = cps[-1] if cps else None

PROCESSOR_FALLBACK = os.environ.get("WHISPER_PROCESSOR_FALLBACK", MODEL_ID).strip()


def _processor_source(model_or_ckpt_path: str) -> str:
    """Use checkpoint processor if present; otherwise fall back to the base Whisper processor."""
    if model_or_ckpt_path and os.path.exists(
        os.path.join(model_or_ckpt_path, "preprocessor_config.json")
    ):
        return model_or_ckpt_path
    return PROCESSOR_FALLBACK or MODEL_ID


def _first_feature_mel_dim(ds):
    """Return mel dimension of the first sample's input_features, or None."""
    if len(ds) == 0 or "input_features" not in ds[0]:
        return None
    try:
        return int(np.asarray(ds[0]["input_features"]).shape[0])
    except Exception:
        return None


model_source = latest_checkpoint or MODEL_ID
_dtype = torch.bfloat16 if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1" else torch.float32

model = WhisperForConditionalGeneration.from_pretrained(
    model_source,
    torch_dtype=_dtype,
    **_pretrained_kw(),
)

proc_src = _processor_source(model_source)
log_message(f"Processor source: {proc_src}")

# language="de" pins the processor's tokenizer/decoder prompt for German.
processor = WhisperProcessor.from_pretrained(
    proc_src,
    task="transcribe",
    language="de",
    **_pretrained_kw(),
)

expected_mels = int(getattr(processor.feature_extractor, "feature_size", 0) or 0)
actual_mels = _first_feature_mel_dim(train_dataset)
log_message(f"Feature check: expected_mels={expected_mels}, actual_train_mels={actual_mels}")

if expected_mels and actual_mels and expected_mels != actual_mels:
    raise ValueError(
        f"Feature mismatch: model expects {expected_mels} mel bins, "
        f"but German train dataset has {actual_mels}. "
        "Use 80-mel processed German datasets for Whisper Base/Small/Medium "
        "and *_128mel German datasets for Whisper Large-v3."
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


GERMAN_MAX_STEPS = int(os.environ.get("GERMAN_MAX_STEPS", "1000"))
GERMAN_WARMUP_STEPS = int(os.environ.get("GERMAN_WARMUP_STEPS", "200"))
GERMAN_EVAL_STEPS = int(os.environ.get("GERMAN_EVAL_STEPS", "200"))
GERMAN_SAVE_STEPS = int(os.environ.get("GERMAN_SAVE_STEPS", str(GERMAN_EVAL_STEPS)))
GERMAN_LOGGING_STEPS = int(os.environ.get("GERMAN_LOGGING_STEPS", "50"))
GERMAN_EARLY_STOPPING_PATIENCE = int(os.environ.get("GERMAN_EARLY_STOPPING_PATIENCE", "5"))
SAVE_TOTAL_LIMIT = int(os.environ.get("WHISPER_SAVE_TOTAL_LIMIT", "2"))

log_message(
    "Training config: "
    f"max_steps={GERMAN_MAX_STEPS}, warmup_steps={GERMAN_WARMUP_STEPS}, "
    f"eval_steps={GERMAN_EVAL_STEPS}, save_steps={GERMAN_SAVE_STEPS}, "
    f"save_total_limit={SAVE_TOTAL_LIMIT}, "
    f"early_stopping_patience={GERMAN_EARLY_STOPPING_PATIENCE}"
)


training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    gradient_checkpointing=True,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,
    weight_decay=0.01,
    max_steps=GERMAN_MAX_STEPS,
    warmup_steps=GERMAN_WARMUP_STEPS,
    eval_strategy="steps",
    eval_steps=GERMAN_EVAL_STEPS,
    logging_steps=GERMAN_LOGGING_STEPS,
    save_strategy="steps",
    save_steps=GERMAN_SAVE_STEPS,
    save_total_limit=SAVE_TOTAL_LIMIT,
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
    callbacks=[EarlyStoppingCallback(early_stopping_patience=GERMAN_EARLY_STOPPING_PATIENCE)],
)

train_resume = None if TRAIN_FROM_BASE else latest_checkpoint
log_message(f"Training; resume_from_checkpoint={train_resume}")

train_output = trainer.train(resume_from_checkpoint=train_resume)

best_checkpoint = trainer.state.best_model_checkpoint or output_dir
best_metric = trainer.state.best_metric

best_ckpt_file = os.path.join(output_dir, "best_checkpoint.txt")
with open(best_ckpt_file, "w", encoding="utf-8") as f:
    f.write(str(best_checkpoint) + "\n")

log_message(f"Best checkpoint selected by validation WER: {best_checkpoint}")
log_message(f"Best validation WER: {best_metric}")

# ---- overfitting / training-curve summary ----
history = trainer.state.log_history

eval_rows = [h for h in history if "eval_wer" in h]
train_loss_rows = [h for h in history if "loss" in h and "eval_loss" not in h]

best_eval_row = min(eval_rows, key=lambda x: x.get("eval_wer", float("inf"))) if eval_rows else {}
last_eval_row = eval_rows[-1] if eval_rows else {}

best_eval_wer = best_eval_row.get("eval_wer")
last_eval_wer = last_eval_row.get("eval_wer")

# simple diagnostic: validation WER worsens after the best point
overfit_warning = False
if best_eval_wer is not None and last_eval_wer is not None:
    overfit_warning = bool(last_eval_wer > best_eval_wer + 3.0)

summary = {
    "run_tag": RUN_TAG,
    "model_id": MODEL_ID,
    "output_dir": output_dir,
    "best_checkpoint": best_checkpoint,
    "best_validation_wer": best_metric,
    "best_eval_row": best_eval_row,
    "last_eval_row": last_eval_row,
    "last_train_loss_row": train_loss_rows[-1] if train_loss_rows else {},
    "train_samples": len(train_dataset),
    "validation_samples": len(validate_dataset),
    "test_samples": len(test_dataset),
    "max_steps": GERMAN_MAX_STEPS,
    "eval_steps": GERMAN_EVAL_STEPS,
    "save_steps": GERMAN_SAVE_STEPS,
    "save_total_limit": SAVE_TOTAL_LIMIT,
    "early_stopping_patience": GERMAN_EARLY_STOPPING_PATIENCE,
    "overfit_warning": overfit_warning,
    "overfit_rule": "True if last eval_wer > best eval_wer + 3.0 absolute WER points.",
    "log_history": history,
}

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

with open(RESULT_FILE, "w", encoding="utf-8") as result_file:
    result_file.write(f"Best checkpoint: {best_checkpoint}\n")
    result_file.write(f"Best validation WER: {best_metric}\n")
    result_file.write(f"Training summary JSON: {SUMMARY_FILE}\n")
    result_file.write(
        "For paper-style German test WER, run evaluation.evaluate_table1_bootstrap with "
        f"DE_ONLY_<SIZE>_CKPT={best_checkpoint} and "
        f"DE_TEST_PATH={test_processed_path}.\n"
    )

log_message(f"Training summary saved: {SUMMARY_FILE}")
log_message(f"Best checkpoint path saved: {best_ckpt_file}")
log_message(
    "In-training validation WER is for checkpoint selection and overfitting monitoring only. "
    "Reported paper results must come from evaluation/evaluate_table1_bootstrap.py on the held-out German test set."
)
log_message(f"Done. Note: {RESULT_FILE}")
