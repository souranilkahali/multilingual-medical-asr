#!/usr/bin/env python
# coding: utf-8
"""
Whisper-Small general-English fine-tuning control.

This intentionally mirrors the Stage-1 medical English training configuration,
but consumes the size-matched processed LibriSpeech datasets produced by
prepare_general_ft_dataset.py.

Scientific matching target
--------------------------
Medical comparator: whisper-finetuned-whisper-small/checkpoint-400.
Therefore this control stops at step 400. The original Stage-1 schedule uses
warmup_steps=500, so the complete first 400 optimization steps use the same
warm-up schedule, LR, effective batch size, weight decay, evaluation cadence,
and save cadence as the medical run.

Defaults:
  train n=997, val n=136
  per-device train batch=8
  gradient accumulation=4  -> effective batch 32
  learning rate=5e-6
  weight decay=0.01
  max_steps=400            -> step-matched checkpoint
  warmup_steps=500
  eval/save every 200
  generation_max_length=225
  EarlyStopping patience=5 (will not govern the 400-step control)

Outputs:
  $ASR_BASE_DIR/whisper-finetuned-whisper-small-general-control/checkpoint-400
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import jiwer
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
BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _WORKSPACE))
os.makedirs(BASE, exist_ok=True)

MODEL_ID = os.environ.get("WHISPER_BASE_MODEL_ID", "openai/whisper-small").strip()
TRAIN_DIR = os.environ.get(
    "GENERAL_FT_PROCESSED_TRAIN_DIR",
    os.path.join(BASE, "processed_general_train_dataset"),
)
VAL_DIR = os.environ.get(
    "GENERAL_FT_PROCESSED_VAL_DIR",
    os.path.join(BASE, "processed_general_validate_dataset"),
)
OUTPUT_DIR = os.environ.get(
    "GENERAL_FT_OUTPUT_DIR",
    os.path.join(BASE, "whisper-finetuned-whisper-small-general-control"),
)
RESUME = os.environ.get("GENERAL_FT_RESUME_CHECKPOINT", "").strip() or None

EXPECTED_TRAIN_N = int(os.environ.get("GENERAL_FT_TRAIN_N", "997"))
EXPECTED_VAL_N = int(os.environ.get("GENERAL_FT_VAL_N", "136"))
TRAIN_BS = int(os.environ.get("GENERAL_FT_TRAIN_BS", "8"))
EVAL_BS = int(os.environ.get("GENERAL_FT_EVAL_BS", "4"))
GRAD_ACCUM = int(os.environ.get("GENERAL_FT_GRAD_ACCUM", "4"))
LR = float(os.environ.get("GENERAL_FT_LEARNING_RATE", "5e-6"))
WEIGHT_DECAY = float(os.environ.get("GENERAL_FT_WEIGHT_DECAY", "0.01"))
MAX_STEPS = int(os.environ.get("GENERAL_FT_MAX_STEPS", "400"))
WARMUP_STEPS = int(os.environ.get("GENERAL_FT_WARMUP_STEPS", "500"))
EVAL_STEPS = int(os.environ.get("GENERAL_FT_EVAL_STEPS", "200"))
SAVE_STEPS = int(os.environ.get("GENERAL_FT_SAVE_STEPS", "200"))
LOGGING_STEPS = int(os.environ.get("GENERAL_FT_LOGGING_STEPS", "100"))
SEED = int(os.environ.get("GENERAL_FT_SEED", "42"))
USE_BF16 = os.environ.get("WHISPER_USE_BF16", "0").strip() == "1"

_LOCAL_ONLY = (
    os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
    or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() == "1"
)


def _pretrained_kw() -> dict[str, bool]:
    return {"local_files_only": True} if _LOCAL_ONLY else {}


def require_dir(path: str, label: str) -> None:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Missing {label}: {path}")


for p, label in ((TRAIN_DIR, "general train dataset"), (VAL_DIR, "general validation dataset")):
    require_dir(p, label)

train_dataset = load_from_disk(TRAIN_DIR)
val_dataset = load_from_disk(VAL_DIR)
if len(train_dataset) != EXPECTED_TRAIN_N or len(val_dataset) != EXPECTED_VAL_N:
    raise ValueError(
        "General-control dataset is not size matched: "
        f"train={len(train_dataset)} (expected {EXPECTED_TRAIN_N}), "
        f"val={len(val_dataset)} (expected {EXPECTED_VAL_N})."
    )

_dtype = torch.bfloat16 if USE_BF16 else torch.float32
model = WhisperForConditionalGeneration.from_pretrained(
    RESUME or MODEL_ID,
    torch_dtype=_dtype,
    **_pretrained_kw(),
)
processor = WhisperProcessor.from_pretrained(
    RESUME or MODEL_ID,
    task="transcribe",
    language="english",
    **_pretrained_kw(),
)


class DataCollatorWhisper:
    def __init__(self, proc):
        self.processor = proc

    def __call__(self, features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        if USE_BF16:
            batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids.copy()
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    return {"wer": 100.0 * jiwer.wer(label_str, pred_str)}


Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
run_config = {
    "experiment": "general-domain control",
    "model_id": MODEL_ID,
    "train_dir": TRAIN_DIR,
    "val_dir": VAL_DIR,
    "train_n": len(train_dataset),
    "val_n": len(val_dataset),
    "per_device_train_batch_size": TRAIN_BS,
    "per_device_eval_batch_size": EVAL_BS,
    "gradient_accumulation_steps": GRAD_ACCUM,
    "effective_batch_size": TRAIN_BS * GRAD_ACCUM,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "max_steps": MAX_STEPS,
    "warmup_steps": WARMUP_STEPS,
    "eval_steps": EVAL_STEPS,
    "save_steps": SAVE_STEPS,
    "logging_steps": LOGGING_STEPS,
    "seed": SEED,
    "step_matched_checkpoint": os.path.join(OUTPUT_DIR, f"checkpoint-{MAX_STEPS}"),
    "note": "Use checkpoint-400 for the medical-vs-general drift comparison; do not substitute best_model_checkpoint.",
}
with open(os.path.join(OUTPUT_DIR, "general_control_run_config.json"), "w", encoding="utf-8") as f:
    json.dump(run_config, f, indent=2)
print(json.dumps(run_config, indent=2))

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    gradient_checkpointing=True,
    per_device_train_batch_size=TRAIN_BS,
    per_device_eval_batch_size=EVAL_BS,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    weight_decay=WEIGHT_DECAY,
    max_steps=MAX_STEPS,
    warmup_steps=WARMUP_STEPS,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    logging_steps=LOGGING_STEPS,
    save_steps=SAVE_STEPS,
    save_total_limit=int(os.environ.get("WHISPER_SAVE_TOTAL_LIMIT", "3")),
    fp16=not USE_BF16,
    bf16=USE_BF16,
    predict_with_generate=True,
    generation_max_length=225,
    report_to=[],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=False,
    seed=SEED,
    data_seed=SEED,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorWhisper(processor),
    processing_class=processor.tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
)

trainer.train(resume_from_checkpoint=RESUME)

step_ckpt = os.path.join(OUTPUT_DIR, f"checkpoint-{MAX_STEPS}")
if not os.path.isdir(step_ckpt):
    raise RuntimeError(
        f"Expected step-matched checkpoint was not written: {step_ckpt}. "
        "Do not continue to drift analysis until this is resolved."
    )
print(f"READY: step-matched general control checkpoint: {step_ckpt}")
