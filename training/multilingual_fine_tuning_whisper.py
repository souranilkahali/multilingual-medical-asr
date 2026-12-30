#!/usr/bin/env python
# coding: utf-8
"""
Multilingual Whisper fine-tuning (EN+DE). Uses ASR_BASE_DIR, English checkpoint fallback,
language-stratified split, optional SpecAugment collator.
"""
import os
import sys
import glob

import numpy as np
import torch
import random
import pickle
import datetime
import time
from datasets import concatenate_datasets, load_from_disk
from transformers import (
    EarlyStoppingCallback,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import jiwer
from tqdm import tqdm

# Data and outputs default to <repo>/workspace, which Git ignores (override with ASR_BASE_DIR).
_WORKSPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
_DEFAULT_ASR_BASE = _WORKSPACE
_DEFAULT_GERMAN_RAW = os.path.join(_DEFAULT_ASR_BASE, "german_dataset")

BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _DEFAULT_ASR_BASE))
os.makedirs(BASE, exist_ok=True)

_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1" or os.environ.get(
    "TRANSFORMERS_OFFLINE", ""
).strip() == "1"


def _pretrained_kw():
    """Return kwargs for Hugging Face from_pretrained when running without Hub network access."""
    return {"local_files_only": True} if _LOCAL_ONLY else {}


def p(*parts):
    """Join path segments under ASR_BASE_DIR."""
    return os.path.join(BASE, *parts)

_LOG_DIR = p("logs")
os.makedirs(_LOG_DIR, exist_ok=True)

RUN_TAG = os.environ.get("MULTILINGUAL_RUN_TAG", "").strip()
if not RUN_TAG:
    RUN_TAG = f"multilingual_{os.environ.get('SLURM_JOB_ID', 'manual')}"

RUN_TAG = "".join(c if c.isalnum() or c in "-_." else "_" for c in RUN_TAG)

LOG_FILE = os.path.join(_LOG_DIR, f"{RUN_TAG}_finetuning_progress.log")
RESULT_FILE_BASE = os.path.join(_LOG_DIR, f"{RUN_TAG}_evaluation_results")

if os.path.exists(f"{RESULT_FILE_BASE}.log"):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULT_FILE = f"{RESULT_FILE_BASE}_{timestamp}.log"
else:
    RESULT_FILE = f"{RESULT_FILE_BASE}.log"


def log_message(message):
    """Print and append the same line to multilingual progress and evaluation log files."""
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(message + "\n")
    with open(RESULT_FILE, "a", encoding="utf-8") as result_log:
        result_log.write(message + "\n")


REGEN_MULTI = os.environ.get("REGENERATE_MULTILINGUAL_SPLITS", "0").strip() == "1"
USE_AUG = os.environ.get("USE_WHISPER_AUGMENTATION", "0").strip() == "1"
USE_SEP_AUG_OUT = os.environ.get("USE_SEPARATE_AUG_OUTPUT", "0").strip() == "1"

ENGLISH_TRAIN_PATH = os.environ.get("PROCESSED_EN_TRAIN_DIR", "").strip() or p("processed_train_dataset")
ENGLISH_VAL_PATH = os.environ.get("PROCESSED_EN_VAL_DIR", "").strip() or p("processed_validate_dataset")
ENGLISH_TEST_PATH = os.environ.get("PROCESSED_EN_TEST_DIR", "").strip() or p("processed_test_dataset")
GERMAN_TRAIN_PATH = os.environ.get("PROCESSED_DE_TRAIN_DIR", "").strip() or p("processed_german_train_dataset")
GERMAN_VAL_PATH = os.environ.get("PROCESSED_DE_VAL_DIR", "").strip() or p("processed_german_validate_dataset")
GERMAN_TEST_PATH = os.environ.get("PROCESSED_DE_TEST_DIR", "").strip() or p("processed_german_test_dataset")
COMBINED_TRAIN_PATH = os.environ.get("PROCESSED_ML_TRAIN_DIR", "").strip() or p("processed_multilingual_train_dataset")
COMBINED_VALIDATE_PATH = os.environ.get("PROCESSED_ML_VAL_DIR", "").strip() or p("processed_multilingual_validate_dataset")
COMBINED_TEST_PATH = os.environ.get("PROCESSED_ML_TEST_DIR", "").strip() or p("processed_multilingual_test_dataset")

english_ckpt_root = os.environ.get("WHISPER_ENGLISH_CHECKPOINT", p("whisper-finetuned")).strip()
_ml_tag = os.path.basename(english_ckpt_root.rstrip("/"))
checkpoint_dir = os.environ.get("WHISPER_MULTILINGUAL_OUTPUT_DIR", "").strip() or p(f"{_ml_tag}-multilingual")

PROCESSOR_FALLBACK = os.environ.get(
    "WHISPER_PROCESSOR_FALLBACK",
    os.environ.get("WHISPER_BASE_MODEL_ID", english_ckpt_root),
).strip()


def _processor_source(model_or_ckpt_path: str) -> str:
    """Use checkpoint processor if present; otherwise fall back to original Whisper processor."""
    if model_or_ckpt_path and os.path.exists(
        os.path.join(model_or_ckpt_path, "preprocessor_config.json")
    ):
        return model_or_ckpt_path
    return PROCESSOR_FALLBACK or model_or_ckpt_path

log_message("Starting multilingual dataset preparation...")
log_message(
    f"ASR_BASE_DIR={BASE} (raw German Audio/Transcripts often under {_DEFAULT_GERMAN_RAW}; "
    "this script loads processed_german_train_dataset under ASR_BASE_DIR only)"
)
log_message(
    "Multilingual shards: load existing processed_multilingual_{train,validate,test}_dataset "
    "from disk unless any missing or REGENERATE_MULTILINGUAL_SPLITS=1; otherwise concatenate "
    "aligned English and German processed train/validate/test (same split id), stripping extra columns."
)


def _strip_to_whisper_core(ds):
    """Drop non-core columns so EN/DE processed shards share the same schema before concatenation."""
    keep = ("input_features", "labels", "text")
    drop = [c for c in ds.column_names if c not in keep]
    if drop:
        return ds.remove_columns(drop)
    return ds


def _concat_en_de(en_path: str, de_path: str, lang_en: str, lang_de: str):
    en_ds = _strip_to_whisper_core(load_from_disk(en_path))
    de_ds = _strip_to_whisper_core(load_from_disk(de_path))
    en_ds = en_ds.add_column("language", [lang_en] * len(en_ds))
    de_ds = de_ds.add_column("language", [lang_de] * len(de_ds))
    return concatenate_datasets([en_ds, de_ds])


def build_aligned_multilingual_processed():
    """Build train/val/test multilingual datasets from aligned English and German processed dirs."""
    return (
        _concat_en_de(ENGLISH_TRAIN_PATH, GERMAN_TRAIN_PATH, "en", "de"),
        _concat_en_de(ENGLISH_VAL_PATH, GERMAN_VAL_PATH, "en", "de"),
        _concat_en_de(ENGLISH_TEST_PATH, GERMAN_TEST_PATH, "en", "de"),
    )


combined_exists = all(
    os.path.exists(x) for x in (COMBINED_TRAIN_PATH, COMBINED_VALIDATE_PATH, COMBINED_TEST_PATH)
)

if combined_exists and not REGEN_MULTI:
    log_message("Loading existing processed multilingual datasets...")
    train_dataset = load_from_disk(COMBINED_TRAIN_PATH)
    validate_dataset = load_from_disk(COMBINED_VALIDATE_PATH)
    test_dataset = load_from_disk(COMBINED_TEST_PATH)
else:
    log_message("Building aligned EN+DE multilingual datasets (train/val/test from mono splits)...")
    for label, path in (
        ("English train", ENGLISH_TRAIN_PATH),
        ("English val", ENGLISH_VAL_PATH),
        ("English test", ENGLISH_TEST_PATH),
        ("German train", GERMAN_TRAIN_PATH),
        ("German val", GERMAN_VAL_PATH),
        ("German test", GERMAN_TEST_PATH),
    ):
        if not os.path.isdir(path):
            log_message(f"ERROR: missing processed dataset ({label}): {path}")
            sys.exit(1)
    train_dataset, validate_dataset, test_dataset = build_aligned_multilingual_processed()
    log_message(
        f"EN+DE train={len(train_dataset)} val={len(validate_dataset)} test={len(test_dataset)}"
    )
    train_dataset.save_to_disk(COMBINED_TRAIN_PATH)
    validate_dataset.save_to_disk(COMBINED_VALIDATE_PATH)
    test_dataset.save_to_disk(COMBINED_TEST_PATH)

log_message(f"Train={len(train_dataset)} Val={len(validate_dataset)} Test={len(test_dataset)}")

latest_checkpoint = None
resume_path = None
ml_glob = sorted(glob.glob(os.path.join(checkpoint_dir, "checkpoint-*")), key=os.path.getctime)

required_resume = [
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "training_args.bin",
    "model.safetensors",
]

if ml_glob:
    cand = ml_glob[-1]
    files = set(os.listdir(cand))
    miss = [f for f in required_resume if f not in files]
    if not miss:
        latest_checkpoint = cand
        log_message(f"Multilingual checkpoint for resume: {latest_checkpoint}")
    else:
        log_message(f"Incomplete multilingual checkpoint {cand}: {miss} — will try English fallback.")

if latest_checkpoint is None:
    eng_candidates = sorted(
        glob.glob(os.path.join(english_ckpt_root, "checkpoint-*")), key=os.path.getctime
    )
    load_path = eng_candidates[-1] if eng_candidates else english_ckpt_root
    if not os.path.isdir(load_path):
        log_message(f"ERROR: No multilingual checkpoint and English path invalid: {load_path}")
        sys.exit(1)
    log_message(f"Loading weights from English checkpoint (fresh multilingual optimizer): {load_path}")
    resume_path = None
    try:
        import torch.serialization

        torch.serialization.add_safe_globals(["numpy.core.multiarray._reconstruct"])
    except Exception:
        pass
    _dtype = torch.bfloat16 if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(
        load_path,
        torch_dtype=_dtype,
        use_safetensors=True,
        ignore_mismatched_sizes=True,
        **_pretrained_kw(),
    )
    proc_src = _processor_source(load_path)
    log_message(f"Processor source: {proc_src}")

    processor = WhisperProcessor.from_pretrained(
        proc_src, task="transcribe", language="en", **_pretrained_kw()
    )
else:
    resume_path = latest_checkpoint
    try:
        import torch.serialization

        torch.serialization.add_safe_globals(["numpy.core.multiarray._reconstruct"])
    except Exception:
        pass
    _dtype = torch.bfloat16 if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(
        latest_checkpoint,
        torch_dtype=_dtype,
        use_safetensors=True,
        ignore_mismatched_sizes=True,
        **_pretrained_kw(),
    )
    proc_src = _processor_source(latest_checkpoint)
    log_message(f"Processor source: {proc_src}")

    processor = WhisperProcessor.from_pretrained(
        proc_src, task="transcribe", language="en", **_pretrained_kw()
    )
    opt = os.path.join(latest_checkpoint, "optimizer.pt")
    sch = os.path.join(latest_checkpoint, "scheduler.pt")
    if os.path.exists(opt):
        torch.load(opt, map_location="cpu")
    if os.path.exists(sch):
        torch.load(sch, map_location="cpu")
    rng_path = os.path.join(latest_checkpoint, "rng_state.pth")
    if os.path.exists(rng_path):
        try:
            os.remove(rng_path)
            log_message("Removed rng_state.pth to avoid version mismatch.")
        except OSError:
            pass

if _LOCAL_ONLY:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def compute_metrics(pred):
    """Seq2SeqTrainer callback: decode preds/labels and return WER percent via evaluate WER."""
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    return {"wer": 100 * jiwer.wer(label_str, pred_str)}


out_dir = p("whisper-finetuned-multilingual-aug") if (USE_AUG and USE_SEP_AUG_OUT) else checkpoint_dir

training_args = Seq2SeqTrainingArguments(
    output_dir=out_dir,
    gradient_checkpointing=True,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=1e-6,
    weight_decay=0.01,
    max_steps=5000,
    warmup_steps=500,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=200,
    logging_steps=100,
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
    logging_dir=_LOG_DIR,
    logging_first_step=True,
    logging_nan_inf_filter=False,
)


class DataCollatorWhisper:
    """Pad log-mel inputs and token labels into a batch dict for Whisper Seq2Seq training."""

    def __init__(self, proc):
        """Store the WhisperProcessor used for feature extraction and tokenizer padding."""
        self.processor = proc

    def __call__(self, features):
        """Collate a list of dataset rows into padded tensors with masked label padding."""
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1":
            batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


class DataCollatorWhisperWithAugmentation(DataCollatorWhisper):
    """Same as DataCollatorWhisper but optionally applies SpecAugment-style noise on input_features."""

    def __call__(self, features):
        """Collate a batch and optionally apply SpecAugment-style augmentation to log-mel features."""
        batch = super().__call__(features)
        if USE_AUG:
            try:
                from training.augmentation import apply_augmentation

                batch["input_features"] = apply_augmentation(
                    batch["input_features"], spec_augment=True, noise=True, training=True
                )
            except Exception as e:
                log_message(f"Augmentation skipped: {e}")
        return batch


data_collator = DataCollatorWhisperWithAugmentation(processor) if USE_AUG else DataCollatorWhisper(processor)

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

log_message(f"trainer.train(resume_from_checkpoint={resume_path})")
trainer.train(resume_from_checkpoint=resume_path)

try:
    ckpts = glob.glob(os.path.join(out_dir, "checkpoint-*"))
    if ckpts:
        latest_cp = max(ckpts, key=os.path.getctime)
        rng_state_path = os.path.join(latest_cp, "rng_state.pth")
        rng_state = {
            "python": pickle.dumps(random.getstate()),
            "numpy": pickle.dumps(np.random.get_state()),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
        torch.save(rng_state, rng_state_path)
        log_message(f"Saved RNG state to {rng_state_path}")
except Exception as e:
    log_message(f"RNG save warning: {e}")


def evaluate_model_with_progress(model, test_dataset, processor, batch_size=8, num_samples_to_log=5):
    """Greedy-decode the full test set in batches and log sample pairs plus aggregate WER."""
    predictions, references = [], []
    dataset = [test_dataset[i] for i in range(len(test_dataset)) if "input_features" in test_dataset[i]]
    if not dataset:
        log_message("No valid test samples.")
        return None
    batches = [dataset[i : i + batch_size] for i in range(0, len(dataset), batch_size)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample_logs = []
    with tqdm(total=len(dataset), desc="Evaluating", unit="sample") as pbar:
        for idx, batch in enumerate(batches):
            try:
                input_features = torch.tensor(
                    [item["input_features"] for item in batch], dtype=torch.bfloat16 if os.environ.get("WHISPER_USE_BF16", "0").strip() == "1" else torch.float32
                ).to(dev)
                with torch.no_grad():
                    preds = model.generate(input_features)
                pred_texts = [processor.decode(pred, skip_special_tokens=True) for pred in preds]
                refs = [item["text"] for item in batch]
                predictions.extend(pred_texts)
                references.extend(refs)
                if len(sample_logs) < num_samples_to_log:
                    sample_logs.extend(zip(pred_texts, refs))
                pbar.update(len(batch))
            except Exception as e:
                log_message(f"Batch {idx} error: {e}")
    if not predictions:
        return None
    wer = 100 * jiwer.wer(references, predictions)
    log_message(f"Test WER: {wer:.2f}%")
    return wer


log_message("Evaluating on test set (sanity check only)...")
evaluate_model_with_progress(model, test_dataset, processor)
log_message(
    "For reported multilingual WER, run evaluation.evaluate_table1_bootstrap with "
    f"ML_TEST_PATH={COMBINED_TEST_PATH} (and EN_TO_ENDE_<SIZE>_CKPT set to your multilingual checkpoint)."
)
log_message("Multilingual pipeline finished.")
