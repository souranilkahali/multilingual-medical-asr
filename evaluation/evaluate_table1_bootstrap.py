#!/usr/bin/env python
# coding: utf-8
"""
Table I bootstrap evaluator: decode every checkpoint × test-set cell once, cache
per-utterance (ref, pred, sem_cos_sim) to JSONL, then bootstrap WER / CER / SemScore
with confidence intervals.

Two phases, controlled by PHASE env var:
  PHASE=decode    Phase A only: GPU decode + save predictions/<cell_id>.jsonl
  PHASE=bootstrap Phase B only: CPU bootstrap over cached JSONLs -> results JSON+CSV
  PHASE=all       (default) both, in sequence

Test-set selection (matches the protocol used to produce the paper's existing numbers):
  - Zero-shot, English-only FT, English-only-on-DE transfer, and German-only FT
    cells decode against the mono EN / DE processed test sets.
  - EN→EN+DE continuation and Direct EN+DE FT cells decode against the multilingual
    processed test set, internally filtered by the `language` column to the requested subset.
  - Whisper-Large-v3 cells use the corresponding *_128mel datasets; everything else
    (and all Wav2Vec2) uses the 80-mel datasets.

Filtering (re-run a subset):
  BOOTSTRAP_ONLY_CELLS  Comma-separated cell_ids for Phase A. Empty = all.
  BOOTSTRAP_ONLY_ROWS   Comma-separated row_ids for Phase B. Empty = all.
  FORCE_REDECODE=1      Re-decode even if JSONL already exists.
  FORCE_REBOOT=1        Re-bootstrap even if row already exists in results JSON.

Bootstrap parameters:
  N_BOOT (default 1000)
  BOOT_SEED (default 42)

Checkpoint paths (all optional — cells whose checkpoint is empty or whose path
doesn't exist are skipped with a warning, allowing partial passes):

  Base / zero-shot Whisper checkpoints:
    WHISPER_BASE_CKPT,
    WHISPER_SMALL_CKPT,
    WHISPER_MEDIUM_CKPT,
    WHISPER_LARGE_V3_CKPT

  English-only fine-tuned checkpoints:
    EN_ONLY_BASE_CKPT        or legacy STAGE1_BASE_CKPT
    EN_ONLY_SMALL_CKPT       or legacy STAGE1_SMALL_CKPT
    EN_ONLY_MEDIUM_CKPT      or legacy STAGE1_MEDIUM_CKPT
    EN_ONLY_LARGE_V3_CKPT    or legacy STAGE1_LARGE_CKPT

  German-only fine-tuned diagnostic checkpoints:
    DE_ONLY_BASE_CKPT        or legacy GERMAN_ONLY_BASE_CKPT
    DE_ONLY_SMALL_CKPT       or legacy GERMAN_ONLY_SMALL_CKPT
    DE_ONLY_MEDIUM_CKPT      or legacy GERMAN_ONLY_MEDIUM_CKPT
    DE_ONLY_LARGE_V3_CKPT    or legacy GERMAN_ONLY_LARGE_CKPT

  EN→EN+DE continuation checkpoints:
    EN_TO_ENDE_BASE_CKPT     or legacy STAGE2_BASE_CKPT
    EN_TO_ENDE_SMALL_CKPT    or legacy STAGE2_SMALL_CKPT
    EN_TO_ENDE_MEDIUM_CKPT   or legacy STAGE2_MEDIUM_CKPT
    EN_TO_ENDE_LARGE_V3_CKPT or legacy STAGE2_LARGE_CKPT

  Direct EN+DE fine-tuned checkpoints:
    DIRECT_ENDE_BASE_CKPT     or legacy DIRECT_BASE_CKPT
    DIRECT_ENDE_SMALL_CKPT    or legacy DIRECT_SMALL_CKPT
    DIRECT_ENDE_MEDIUM_CKPT   or legacy DIRECT_MEDIUM_CKPT
    DIRECT_ENDE_LARGE_V3_CKPT or legacy DIRECT_LARGE_CKPT

  Wav2Vec2 / CTC baselines:
    WAV2VEC2_BASE_960H,
    WAV2VEC2_LV60,
    WAV2VEC2_XLSR53_DE

Outputs:
  predictions/table1_predictions/<cell_id>.jsonl  per-utterance refs/preds/sem
  predictions/table1_predictions/_manifest.json   decode metadata
  results/table1_bootstrap_results.json           bootstrap stats keyed by row_id
  results/table1_bootstrap_results.csv            flat, paste-ready for Table I
  logs/table1_bootstrap.log                       progress log
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import sys

import jiwer
import numpy as np
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)
from sentence_transformers import SentenceTransformer, util as st_util

try:
    import soundfile as sf
    import librosa
except Exception as e:
    sf = None
    librosa = None
    _AUDIO_IMPORT_ERR = e
else:
    _AUDIO_IMPORT_ERR = None

# ─────────────────────────────────────────────────────────────────────────────
# Env / paths
# ─────────────────────────────────────────────────────────────────────────────
# Data and outputs default to <repo>/workspace, which Git ignores (override with ASR_BASE_DIR).
_WORKSPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")
BASE = os.path.abspath(os.environ.get("ASR_BASE_DIR", _WORKSPACE))

PREFIX_FROM = os.environ.get("AUDIO_PATH_PREFIX_FROM", "").strip()
PREFIX_TO = os.environ.get("AUDIO_PATH_PREFIX_TO", "").strip()
TARGET_SR = 16000

KAGGLE_RECORDINGS_ROOT = os.environ.get(
    "KAGGLE_RECORDINGS_ROOT",
    os.path.join(
        BASE,
        "kaggle_english_medical_speech_data",
        "medical_speech_transcription_intent",
        "recordings",
    ),
)
GERMAN_AUDIO_ROOT = os.environ.get(
    "GERMAN_AUDIO_ROOT", os.path.join(BASE, "german_dataset", "Audio")
)

# Mono EN / DE test sets (used by zero-shot, Stage 1, A2)
EN_TEST_80MEL = os.environ.get("EN_TEST_PATH", os.path.join(BASE, "processed_test_dataset"))
DE_TEST_80MEL = os.environ.get("DE_TEST_PATH", os.path.join(BASE, "processed_german_test_dataset"))
EN_TEST_128MEL = os.environ.get(
    "EN_TEST_PATH_128MEL", os.path.join(BASE, "processed_test_dataset_128mel")
)
DE_TEST_128MEL = os.environ.get(
    "DE_TEST_PATH_128MEL", os.path.join(BASE, "processed_german_test_dataset_128mel")
)

# Multilingual combined test sets (used by Stage 2 ML-FT and Direct EN+DE)
ML_TEST_80MEL = os.environ.get(
    "ML_TEST_PATH", os.path.join(BASE, "processed_multilingual_test_dataset")
)
ML_TEST_128MEL = os.environ.get(
    "ML_TEST_PATH_128MEL", os.path.join(BASE, "processed_multilingual_test_dataset_128mel")
)

SEM_MODEL_ID = os.environ.get(
    "SEM_MODEL_ID", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

PHASE = os.environ.get("PHASE", "all").strip().lower()
ONLY_CELLS = {x.strip() for x in os.environ.get("BOOTSTRAP_ONLY_CELLS", "").split(",") if x.strip()}
ONLY_ROWS = {x.strip() for x in os.environ.get("BOOTSTRAP_ONLY_ROWS", "").split(",") if x.strip()}
FORCE_REDECODE = os.environ.get("FORCE_REDECODE", "0").strip() == "1"
FORCE_REBOOT = os.environ.get("FORCE_REBOOT", "0").strip() == "1"
N_BOOT = int(os.environ.get("N_BOOT", "1000"))
BOOT_SEED = int(os.environ.get("BOOT_SEED", "42"))

_LOCAL_ONLY = (
    os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
    or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() == "1"
)


def _pretrained_kw():
    return {"local_files_only": True} if _LOCAL_ONLY else {}


PRED_DIR = os.path.join(BASE, "predictions", "table1_predictions")
RES_DIR = os.path.join(BASE, "results")
LOG_DIR = os.path.join(BASE, "logs")
for d in (PRED_DIR, RES_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)

PRED_MANIFEST = os.path.join(PRED_DIR, "_manifest.json")
RESULTS_JSON = os.path.join(RES_DIR, "table1_bootstrap_results.json")
RESULTS_CSV = os.path.join(RES_DIR, "table1_bootstrap_results.csv")
LOG_FILE = os.path.join(LOG_DIR, "table1_bootstrap.log")


def log_message(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Audio path resolution
# ─────────────────────────────────────────────────────────────────────────────
def _remap_path(path: str) -> str:
    if PREFIX_FROM and path:
        return str(path).replace(PREFIX_FROM, PREFIX_TO)
    return str(path)


def _load_wav_16k(path: str) -> np.ndarray:
    if sf is None or librosa is None:
        raise RuntimeError(f"soundfile/librosa missing: {_AUDIO_IMPORT_ERR}")
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    return audio.astype(np.float32)


_ML_TEXT_LOOKUP: dict[str, dict[str, tuple[str, str]]] | None = None


def _build_ml_text_lookup() -> dict[str, dict[str, tuple[str, str]]]:
    """Text -> (file_name, group_id) lookup, built from the mono 80-mel test sets.

    The multilingual processed datasets drop file_name/group_id (kept only
    input_features/labels/text/language), so when the slow-path audio re-extract
    needs the raw audio for a multilingual row, we recover it by text key from
    the mono test sets. Mel size doesn't matter here — both 80-mel and 128-mel
    mono datasets carry the same text/file_name/group_id columns.
    """
    global _ML_TEXT_LOOKUP
    if _ML_TEXT_LOOKUP is not None:
        return _ML_TEXT_LOOKUP
    lookup: dict[str, dict[str, tuple[str, str]]] = {"en": {}, "de": {}}
    for lang, path in (("en", EN_TEST_80MEL), ("de", DE_TEST_80MEL)):
        if not os.path.isdir(path):
            continue
        try:
            ds = load_from_disk(path)
        except Exception:
            continue
        for row in ds:
            text_key = str(row.get("text", ""))
            lookup[lang][text_key] = (
                str(row.get("file_name") or ""),
                str(row.get("group_id") or ""),
            )
    _ML_TEXT_LOOKUP = lookup
    return lookup


def _resolve_audio_path(b: dict) -> str | None:
    file_name = b.get("file_name") or ""
    group_id = b.get("group_id") or ""
    lang = b.get("language") or ""
    text = b.get("text") or ""
    if not file_name and lang:
        info = _build_ml_text_lookup().get(lang, {}).get(text)
        if info:
            file_name, group_id = info
    if not file_name:
        return None
    if os.path.isabs(file_name) and os.path.isfile(file_name):
        return file_name
    if group_id:
        cand = os.path.join(GERMAN_AUDIO_ROOT, group_id, file_name)
        if os.path.isfile(cand):
            return cand
    for split in ("train", "validate", "test"):
        cand = os.path.join(KAGGLE_RECORDINGS_ROOT, split, file_name)
        if os.path.isfile(cand):
            return cand
    return None


def _maybe_reextract_features(batch, processor, device):
    """Fast path when stored mel dim matches processor; else re-extract from raw audio."""
    expected_mels = int(getattr(processor.feature_extractor, "feature_size", 0) or 0)
    stored = batch[0].get("input_features")
    stored_mels = None
    if stored is not None:
        try:
            stored_mels = int(np.asarray(stored).shape[0])
        except Exception:
            stored_mels = None
    if expected_mels and stored_mels and expected_mels == stored_mels:
        feats = torch.tensor(np.stack([item["input_features"] for item in batch]), dtype=torch.float32).to(device)
        return feats
    audios = []
    for b in batch:
        path = _resolve_audio_path(b)
        if not path:
            raise FileNotFoundError(
                f"Cannot re-extract features: file_name={b.get('file_name')!r} "
                f"group_id={b.get('group_id')!r} language={b.get('language')!r}"
            )
        audios.append(_load_wav_16k(_remap_path(path)))
    extracted = processor.feature_extractor(audios, sampling_rate=TARGET_SR, return_tensors="pt")
    return extracted["input_features"].to(device=device, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Sentence-embedding model (shared, lazy-loaded)
# ─────────────────────────────────────────────────────────────────────────────
_SEM_MODEL: SentenceTransformer | None = None
_SEM_LOAD_TRIED = False


def get_sem_model() -> SentenceTransformer | None:
    global _SEM_MODEL, _SEM_LOAD_TRIED
    if _SEM_LOAD_TRIED:
        return _SEM_MODEL
    _SEM_LOAD_TRIED = True
    try:
        _SEM_MODEL = SentenceTransformer(SEM_MODEL_ID)
        log_message(f"SemScore model loaded: {SEM_MODEL_ID}")
    except Exception as e:
        log_message(f"SemScore unavailable ({e}); SemScore will be NaN.")
        _SEM_MODEL = None
    return _SEM_MODEL


def per_utt_semscore(refs: list[str], preds: list[str]) -> list[float]:
    sm = get_sem_model()
    if sm is None or not refs:
        return [float("nan")] * len(refs)
    ref_emb = sm.encode(refs, convert_to_tensor=True, show_progress_bar=False)
    pred_emb = sm.encode(preds, convert_to_tensor=True, show_progress_bar=False)
    cos = st_util.cos_sim(ref_emb, pred_emb).diagonal()
    return [float(x) for x in cos.cpu().tolist()]


# ─────────────────────────────────────────────────────────────────────────────
# Whisper decode
# ─────────────────────────────────────────────────────────────────────────────
def decode_whisper_cell(
    model_path: str,
    processor_fallback: str,
    test_ds,
    language: str,
    batch_size: int | None = None,
) -> tuple[list[str], list[str], list[str]]:
    has_preproc = os.path.exists(os.path.join(model_path, "preprocessor_config.json"))
    proc_src = model_path if has_preproc else processor_fallback
    processor = WhisperProcessor.from_pretrained(
        proc_src, task="transcribe", language=language, **_pretrained_kw()
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_path, **_pretrained_kw())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if batch_size is None:
        batch_size = int(os.environ.get("WHISPER_EVAL_BATCH_SIZE", "4"))
    model.to(device).eval()
    model_dtype = next(model.parameters()).dtype
    try:
        forced_ids = processor.get_decoder_prompt_ids(task="transcribe", language=language)
    except Exception:
        forced_ids = None

    rows = [test_ds[i] for i in range(len(test_ds))]
    refs, preds, utt_ids = [], [], []
    with tqdm(total=len(rows), desc=f"WhisperDecode[{language}]", unit="utt") as pbar:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            try:
                feats = _maybe_reextract_features(batch, processor, device)
                feats = feats.to(dtype=model_dtype)
                with torch.no_grad():
                    gen_kw = {"forced_decoder_ids": forced_ids} if forced_ids is not None else {}
                    out = model.generate(feats, **gen_kw)
                pred_texts = processor.batch_decode(out, skip_special_tokens=True)
                for k, b in enumerate(batch):
                    utt_ids.append(str(b.get("file_name") or f"{start+k}"))
                    refs.append(str(b.get("text", "")))
                    preds.append(pred_texts[k])
                pbar.update(len(batch))
            except Exception as e:
                log_message(f"  whisper batch {start} error: {e!s}")
                pbar.update(len(batch))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return utt_ids, refs, preds


# ─────────────────────────────────────────────────────────────────────────────
# Wav2Vec2 CTC decode
# ─────────────────────────────────────────────────────────────────────────────
def decode_wav2vec2_cell(
    model_id: str, test_ds, batch_size: int = 4
) -> tuple[list[str], list[str], list[str]]:
    processor = Wav2Vec2Processor.from_pretrained(model_id, **_pretrained_kw())
    model = Wav2Vec2ForCTC.from_pretrained(model_id, **_pretrained_kw())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    rows = [test_ds[i] for i in range(len(test_ds))]
    refs, preds, utt_ids = [], [], []
    with tqdm(total=len(rows), desc=f"W2V2Decode[{model_id.split('/')[-1]}]", unit="utt") as pbar:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            wavs, batch_refs, batch_ids = [], [], []
            for b in batch:
                ap = _resolve_audio_path(b)
                if not ap:
                    log_message(f"  w2v2: cannot resolve audio for utt {b.get('file_name')!r}, skipping")
                    continue
                try:
                    wavs.append(_load_wav_16k(_remap_path(ap)))
                    batch_refs.append(str(b.get("text", "")))
                    batch_ids.append(str(b.get("file_name") or ap))
                except Exception as e:
                    log_message(f"  w2v2 wav load error {ap}: {e}")
            if not wavs:
                pbar.update(len(batch))
                continue
            try:
                inputs = processor(
                    wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True
                )
                iv = inputs.input_values.to(device)
                with torch.no_grad():
                    logits = model(iv).logits
                pred_ids = torch.argmax(logits, dim=-1)
                pred_text = processor.batch_decode(pred_ids)
                preds.extend(pred_text)
                refs.extend(batch_refs)
                utt_ids.extend(batch_ids)
            except Exception as e:
                log_message(f"  w2v2 batch {start} error: {e}")
            pbar.update(len(batch))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return utt_ids, refs, preds


# ─────────────────────────────────────────────────────────────────────────────
# JSONL I/O
# ─────────────────────────────────────────────────────────────────────────────
def save_predictions_jsonl(cell_id: str, utt_ids, refs, preds, sem, ref_lang: str) -> str:
    path = os.path.join(PRED_DIR, f"{cell_id}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for u, r, p, s in zip(utt_ids, refs, preds, sem):
            f.write(json.dumps({
                "utt_id": u, "ref": r, "pred": p,
                "ref_lang": ref_lang, "sem_cos_sim": s,
            }, ensure_ascii=False) + "\n")
    return path


def load_predictions_jsonl(cell_id: str) -> dict[str, list]:
    path = os.path.join(PRED_DIR, f"{cell_id}.jsonl")
    refs, preds, sem, utt_ids, langs = [], [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            utt_ids.append(r["utt_id"])
            refs.append(r["ref"])
            preds.append(r["pred"])
            sem.append(float(r.get("sem_cos_sim", float("nan"))))
            langs.append(r.get("ref_lang", ""))
    return {"utt_id": utt_ids, "ref": refs, "pred": preds, "sem": sem, "lang": langs}


def update_manifest(cell_id: str, info: dict) -> None:
    m = {}
    if os.path.isfile(PRED_MANIFEST):
        try:
            with open(PRED_MANIFEST, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            m = {}
    m[cell_id] = info
    with open(PRED_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def _percent_or_nan(refs, preds, fn):
    try:
        return 100.0 * float(fn(refs, preds))
    except Exception:
        return float("nan")


def bootstrap_row(refs: list[str], preds: list[str], sem: list[float],
                  n_boot: int = 1000, seed: int = 42) -> dict:
    n = len(refs)
    out = {"n_utterances": n}
    out["wer"] = {"point": _percent_or_nan(refs, preds, jiwer.wer)}
    out["cer"] = {"point": _percent_or_nan(refs, preds, jiwer.cer)}
    sem_arr = np.array(sem, dtype=float)
    out["semscore"] = {"point": float(np.nanmean(sem_arr)) if n else float("nan")}
    if n == 0:
        for k in ("wer", "cer", "semscore"):
            out[k].update({"boot_mean": float("nan"), "boot_std": float("nan"),
                           "ci_lo": float("nan"), "ci_hi": float("nan")})
        out["n_boot"] = 0
        out["seed"] = seed
        return out
    rng = np.random.default_rng(seed)
    wers, cers, sems = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = [refs[i] for i in idx]
        p = [preds[i] for i in idx]
        wers.append(_percent_or_nan(r, p, jiwer.wer))
        cers.append(_percent_or_nan(r, p, jiwer.cer))
        sems.append(float(np.nanmean(sem_arr[idx])))
    for key, arr in (("wer", wers), ("cer", cers), ("semscore", sems)):
        a = np.array(arr, dtype=float)
        out[key].update({
            "boot_mean": float(np.nanmean(a)),
            "boot_std": float(np.nanstd(a, ddof=1)),
            "ci_lo": float(np.nanpercentile(a, 2.5)),
            "ci_hi": float(np.nanpercentile(a, 97.5)),
        })
    out["n_boot"] = n_boot
    out["seed"] = seed
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Manifests: decode cells and result rows
# ─────────────────────────────────────────────────────────────────────────────
def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default

def _env_any(*names: str, default: str = "") -> str:
    """Return the first non-empty environment variable among names.

    This keeps old variable names working while allowing clearer paper-facing
    aliases such as EN_ONLY_*, DE_ONLY_*, EN_TO_ENDE_*, and DIRECT_ENDE_*.
    """
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return default


def mono_test_set(model_size: str, lang: str) -> str:
    """Mono EN or DE processed test set (used by zero-shot, Stage 1, A2 cells)."""
    is_large = model_size == "largev3"
    if lang == "en":
        return EN_TEST_128MEL if is_large else EN_TEST_80MEL
    if lang == "de":
        return DE_TEST_128MEL if is_large else DE_TEST_80MEL
    return ""


def ml_test_set(model_size: str) -> str:
    """Multilingual combined processed test set (used by Stage 2 ML-FT and Direct EN+DE)."""
    return ML_TEST_128MEL if model_size == "largev3" else ML_TEST_80MEL


def build_decode_cells() -> list[dict]:
    WB = _env("WHISPER_BASE_CKPT", "openai/whisper-base")
    WS = _env("WHISPER_SMALL_CKPT", "openai/whisper-small")
    WM = _env("WHISPER_MEDIUM_CKPT", "openai/whisper-medium")
    WL = _env("WHISPER_LARGE_V3_CKPT", "openai/whisper-large-v3")

    # English-only fine-tuning checkpoints.
    # New aliases are preferred; old STAGE1_* vars remain supported.
    S1B = _env_any("EN_ONLY_BASE_CKPT", "STAGE1_BASE_CKPT")
    S1S = _env_any("EN_ONLY_SMALL_CKPT", "STAGE1_SMALL_CKPT")
    S1M = _env_any("EN_ONLY_MEDIUM_CKPT", "STAGE1_MEDIUM_CKPT")
    S1L = _env_any("EN_ONLY_LARGE_V3_CKPT", "STAGE1_LARGE_CKPT")

    # German-only diagnostic fine-tuning checkpoints.
    # These decode only the German mono test set.
    DEB = _env_any("DE_ONLY_BASE_CKPT", "GERMAN_ONLY_BASE_CKPT")
    DES = _env_any("DE_ONLY_SMALL_CKPT", "GERMAN_ONLY_SMALL_CKPT")
    DEM = _env_any("DE_ONLY_MEDIUM_CKPT", "GERMAN_ONLY_MEDIUM_CKPT")
    DEL = _env_any("DE_ONLY_LARGE_V3_CKPT", "GERMAN_ONLY_LARGE_CKPT")

    # EN→EN+DE continuation checkpoints.
    # New aliases are preferred; old STAGE2_* vars remain supported.
    S2B = _env_any("EN_TO_ENDE_BASE_CKPT", "STAGE2_BASE_CKPT")
    S2S = _env_any("EN_TO_ENDE_SMALL_CKPT", "STAGE2_SMALL_CKPT")
    S2M = _env_any("EN_TO_ENDE_MEDIUM_CKPT", "STAGE2_MEDIUM_CKPT")
    S2L = _env_any("EN_TO_ENDE_LARGE_V3_CKPT", "STAGE2_LARGE_CKPT")

    # Direct EN+DE checkpoints.
    # New aliases are preferred; old DIRECT_* vars remain supported.
    DRB = _env_any("DIRECT_ENDE_BASE_CKPT", "DIRECT_BASE_CKPT")
    DRS = _env_any("DIRECT_ENDE_SMALL_CKPT", "DIRECT_SMALL_CKPT")
    DRM = _env_any("DIRECT_ENDE_MEDIUM_CKPT", "DIRECT_MEDIUM_CKPT")
    DRL = _env_any("DIRECT_ENDE_LARGE_V3_CKPT", "DIRECT_LARGE_CKPT")

    W2V_B = _env("WAV2VEC2_BASE_960H", "facebook/wav2vec2-base-960h")
    W2V_LV60 = _env("WAV2VEC2_LV60", "facebook/wav2vec2-large-960h-lv60-self")
    W2V_DE = _env("WAV2VEC2_XLSR53_DE", "jonatasgrosman/wav2vec2-large-xlsr-53-german")

    cells: list[dict] = []

    def add_whisper(cid, model, fb, ts, lang, lang_filter=None):
        """lang_filter (optional): if set ('en' or 'de'), restrict ts to that subset
        of the multilingual dataset via the `language` column."""
        if not model:
            return
        cells.append({
            "cell_id": cid, "kind": "whisper", "model": model,
            "processor_fallback": fb, "test_set": ts, "language": lang,
            "lang_filter": lang_filter,
        })

    def add_w2v(cid, model, ts, lang):
        if not model:
            return
        cells.append({
            "cell_id": cid, "kind": "wav2vec2", "model": model,
            "test_set": ts, "language": lang, "lang_filter": None,
        })

    # Zero-shot Whisper — mono test sets (no language filter)
    for tag, mid in (("base", WB), ("small", WS), ("medium", WM), ("largev3", WL)):
        add_whisper(f"zs_{tag}_en", mid, mid, mono_test_set(tag, "en"), "english")
        add_whisper(f"zs_{tag}_de", mid, mid, mono_test_set(tag, "de"), "german")

    # Wav2Vec2 zero-shot — mono test sets, raw audio re-loaded by CTC pipeline
    add_w2v("zs_w2v2_base960h_en", W2V_B, EN_TEST_80MEL, "english")
    add_w2v("zs_w2v2_lv60_en", W2V_LV60, EN_TEST_80MEL, "english")
    add_w2v("zs_w2v2_xlsr53_de", W2V_DE, DE_TEST_80MEL, "german")

    # Stage 1 EN-FT on EN — mono EN test set

    # Stage 1 EN-FT on EN — mono EN test set
    for tag, ckpt, fb in (
        ("base", S1B, WB),
        ("small", S1S, WS),
        ("medium", S1M, WM),
        ("largev3", S1L, WL),
    ):
        add_whisper(f"s1_{tag}_en", ckpt, fb, mono_test_set(tag, "en"), "english")


    # A2 diagnostic: Stage 1 EN-FT on DE — mono DE test set (reuses S1 checkpoints)
    for tag, ckpt, fb in (
        ("base", S1B, WB),
        ("small", S1S, WS),
        ("medium", S1M, WM),
        ("largev3", S1L, WL),
    ):
        add_whisper(f"s1_{tag}_de_a2", ckpt, fb, mono_test_set(tag, "de"), "german")

    # German-only diagnostic FT — mono German test set only.
    # No EN or Combined row here, because this is not a multilingual model.
    for tag, ckpt, fb in (
        ("base", DEB, WB),
        ("small", DES, WS),
        ("medium", DEM, WM),
        ("largev3", DEL, WL),
    ):
        add_whisper(f"de_only_{tag}_de", ckpt, fb, mono_test_set(tag, "de"), "german")

    # Stage 2 ML-FT — multilingual test set, filtered to EN or DE by language column

    # Stage 2 ML-FT — multilingual test set, filtered to EN or DE by language column
    for tag, ckpt, fb in (
        ("base", S2B, WB),
        ("small", S2S, WS),
        ("medium", S2M, WM),
        ("largev3", S2L, WL),
    ):
        add_whisper(f"s2_{tag}_en", ckpt, fb, ml_test_set(tag), "english", lang_filter="en")
        add_whisper(f"s2_{tag}_de", ckpt, fb, ml_test_set(tag), "german",  lang_filter="de")

    # Direct EN+DE — multilingual test set, filtered to EN or DE by language column

    # Direct EN+DE — multilingual test set, filtered to EN or DE by language column
    for tag, ckpt, fb in (
        ("base", DRB, WB),
        ("small", DRS, WS),
        ("medium", DRM, WM),
        ("largev3", DRL, WL),
    ):
        add_whisper(f"direct_{tag}_en", ckpt, fb, ml_test_set(tag), "english", lang_filter="en")
        add_whisper(f"direct_{tag}_de", ckpt, fb, ml_test_set(tag), "german",  lang_filter="de")

    return cells


def build_result_rows() -> list[dict]:
    rows: list[dict] = []

    def mono(row_id, cell, model, stage, subset):
        rows.append({"row_id": row_id, "cells": [cell], "model": model,
                     "stage": stage, "subset": subset})

    def union(row_id, cells, model, stage):
        rows.append({"row_id": row_id, "cells": cells, "model": model,
                     "stage": stage, "subset": "Combined"})

    # Zero-shot Whisper: EN / DE (mono cells) + Combined (union of mono cells)
    for tag, label in (("base", "Whisper-Base"), ("small", "Whisper-Small"),
                       ("medium", "Whisper-Medium"), ("largev3", "Whisper-Large-v3")):
        mono(f"zs_{tag}_en", f"zs_{tag}_en", label, "Zero-shot", "EN")
        mono(f"zs_{tag}_de", f"zs_{tag}_de", label, "Zero-shot", "DE")
        union(f"zs_{tag}_combined", [f"zs_{tag}_en", f"zs_{tag}_de"], label, "Zero-shot")

    # Wav2Vec2 zero-shot
    mono("zs_w2v2_base960h_en", "zs_w2v2_base960h_en", "Wav2Vec2-Base-960h", "Zero-shot CTC", "EN")
    mono("zs_w2v2_lv60_en", "zs_w2v2_lv60_en", "Wav2Vec2-LV60", "Zero-shot CTC", "EN")
    mono("zs_w2v2_xlsr53_de", "zs_w2v2_xlsr53_de", "Wav2Vec2-XLSR53-DE", "Zero-shot CTC", "DE")

    # Stage 1 EN-FT + A2 diagnostic (no Combined — EN-FT was never multilingual-trained)

    # English-only FT + cross-lingual DE transfer diagnostic.
    # Keep row IDs as s1_* so existing cached JSONLs/results remain reusable.
    for tag, label in (
        ("base", "Whisper-Base"),
        ("small", "Whisper-Small"),
        ("medium", "Whisper-Medium"),
        ("largev3", "Whisper-Large-v3"),
    ):
        mono(f"s1_{tag}_en", f"s1_{tag}_en", label, "English-only FT", "EN")
        mono(f"s1_{tag}_de_a2", f"s1_{tag}_de_a2", label, "English-only FT (DE transfer eval)", "DE")

    # German-only FT diagnostic.
    # German-only rows are DE-only; no Combined row is reported.
    for tag, label in (
        ("base", "Whisper-Base"),
        ("small", "Whisper-Small"),
        ("medium", "Whisper-Medium"),
        ("largev3", "Whisper-Large-v3"),
    ):
        mono(f"de_only_{tag}_de", f"de_only_{tag}_de", label, "German-only FT", "DE")

    # Stage 2 ML-FT: EN / DE cells decoded against multilingual subsets + Combined (their union)

    # Stage 2 ML-FT: EN / DE cells decoded against multilingual subsets + Combined (their union)
    for tag, label in (
        ("base", "Whisper-Base"),
        ("small", "Whisper-Small"),
        ("medium", "Whisper-Medium"),
        ("largev3", "Whisper-Large-v3"),
    ):
        mono(f"s2_{tag}_en", f"s2_{tag}_en", label, "EN→EN+DE continuation", "EN")
        mono(f"s2_{tag}_de", f"s2_{tag}_de", label, "EN→EN+DE continuation", "DE")
        union(f"s2_{tag}_combined", [f"s2_{tag}_en", f"s2_{tag}_de"], label, "EN→EN+DE continuation")

    # Direct EN+DE: same structure as Stage 2 rows

    # Direct EN+DE: same structure as Stage 2 rows
    for tag, label in (
        ("base", "Whisper-Base"),
        ("small", "Whisper-Small"),
        ("medium", "Whisper-Medium"),
        ("largev3", "Whisper-Large-v3"),
    ):
        mono(f"direct_{tag}_en", f"direct_{tag}_en", label, "Direct EN+DE FT", "EN")
        mono(f"direct_{tag}_de", f"direct_{tag}_de", label, "Direct EN+DE FT", "DE")
        union(f"direct_{tag}_combined", [f"direct_{tag}_en", f"direct_{tag}_de"], label, "Direct EN+DE FT")

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Phase A: decode
# ─────────────────────────────────────────────────────────────────────────────
def _apply_lang_filter(ds, lang_filter: str | None):
    """Return a Dataset view restricted to rows where `language` == lang_filter."""
    if not lang_filter:
        return ds
    if "language" not in ds.column_names:
        raise RuntimeError(
            f"lang_filter={lang_filter!r} requested but loaded dataset has no `language` column"
        )
    keep = [i for i, x in enumerate(ds["language"]) if x == lang_filter]
    if not keep:
        raise RuntimeError(f"lang_filter={lang_filter!r} yielded zero rows; check the dataset")
    return ds.select(keep)


def phase_decode(cells: list[dict]) -> None:
    log_message(f"\n===== PHASE A: decode ({len(cells)} candidate cells) =====")
    # Load each unique test-set path once
    test_paths = {c["test_set"] for c in cells if c.get("test_set")}
    test_cache: dict[str, object] = {}
    for tp in sorted(test_paths):
        if os.path.isdir(tp):
            try:
                test_cache[tp] = load_from_disk(tp)
                log_message(f"  loaded: {tp} (n={len(test_cache[tp])})")
            except Exception as e:
                log_message(f"  WARN: failed to load {tp}: {e}")
                test_cache[tp] = None
        else:
            log_message(f"  WARN: test set missing: {tp}")
            test_cache[tp] = None

    for cell in cells:
        cid = cell["cell_id"]
        if ONLY_CELLS and cid not in ONLY_CELLS:
            continue
        out_path = os.path.join(PRED_DIR, f"{cid}.jsonl")
        if os.path.isfile(out_path) and not FORCE_REDECODE:
            log_message(f"[skip] {cid}: JSONL exists ({out_path}); set FORCE_REDECODE=1 to redo")
            continue
        model = cell["model"]
        test_set_path = cell["test_set"]
        if not model:
            log_message(f"[skip] {cid}: no checkpoint configured")
            continue
        if cell["kind"] == "whisper" and os.path.isabs(model) and not os.path.isdir(model):
            log_message(f"[skip] {cid}: whisper local path missing: {model}")
            continue
        if not test_set_path or test_cache.get(test_set_path) is None:
            log_message(f"[skip] {cid}: test set missing: {test_set_path}")
            continue

        log_message(f"\n--- decode cell {cid} ({cell['kind']}, lang={cell.get('language')}, "
                    f"filter={cell.get('lang_filter')!r}) ---")
        log_message(f"    model    = {model}")
        log_message(f"    test_set = {test_set_path}")

        try:
            ds_for_cell = _apply_lang_filter(test_cache[test_set_path], cell.get("lang_filter"))
            log_message(f"    n_rows after filter = {len(ds_for_cell)}")
        except Exception as e:
            log_message(f"[error] {cid} filter failed: {e!s}")
            continue

        try:
            if cell["kind"] == "whisper":
                utt_ids, refs, preds = decode_whisper_cell(
                    model, cell["processor_fallback"], ds_for_cell, cell["language"]
                )
            elif cell["kind"] == "wav2vec2":
                utt_ids, refs, preds = decode_wav2vec2_cell(model, ds_for_cell)
            else:
                log_message(f"[skip] {cid}: unknown kind {cell['kind']}")
                continue
        except Exception as e:
            log_message(f"[error] {cid} decode failed: {e!s}")
            continue
        if not refs:
            log_message(f"[warn] {cid}: zero utterances decoded; skipping save")
            continue
        sem = per_utt_semscore(refs, preds)
        ref_lang = "en" if cell.get("language") == "english" else ("de" if cell.get("language") == "german" else "")
        path = save_predictions_jsonl(cid, utt_ids, refs, preds, sem, ref_lang)
        update_manifest(cid, {
            "model": model,
            "kind": cell["kind"],
            "test_set": test_set_path,
            "language": cell.get("language"),
            "lang_filter": cell.get("lang_filter"),
            "n_utterances": len(refs),
            "decoded_at": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        try:
            pt_wer = 100.0 * jiwer.wer(refs, preds)
            log_message(f"    saved {path}  (n={len(refs)}, point WER={pt_wer:.2f}%)")
        except Exception:
            log_message(f"    saved {path}  (n={len(refs)})")


# ─────────────────────────────────────────────────────────────────────────────
# Phase B: bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def _load_or_init_results() -> dict:
    if os.path.isfile(RESULTS_JSON):
        try:
            with open(RESULTS_JSON, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_results(results: dict) -> None:
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def _write_csv(results: dict, rows: list[dict]) -> None:
    fieldnames = [
        "row_id", "model", "stage", "subset", "n_utterances",
        "wer_point", "wer_mean", "wer_std", "wer_ci_lo", "wer_ci_hi",
        "cer_point", "cer_mean", "cer_std", "cer_ci_lo", "cer_ci_hi",
        "sem_point", "sem_mean", "sem_std", "sem_ci_lo", "sem_ci_hi",
        "n_boot", "seed", "cells",
    ]
    with open(RESULTS_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            rid = row["row_id"]
            if rid not in results:
                continue
            r = results[rid]
            w.writerow({
                "row_id": rid, "model": row["model"], "stage": row["stage"],
                "subset": row["subset"], "n_utterances": r.get("n_utterances", 0),
                "wer_point": r["wer"]["point"], "wer_mean": r["wer"]["boot_mean"],
                "wer_std": r["wer"]["boot_std"], "wer_ci_lo": r["wer"]["ci_lo"], "wer_ci_hi": r["wer"]["ci_hi"],
                "cer_point": r["cer"]["point"], "cer_mean": r["cer"]["boot_mean"],
                "cer_std": r["cer"]["boot_std"], "cer_ci_lo": r["cer"]["ci_lo"], "cer_ci_hi": r["cer"]["ci_hi"],
                "sem_point": r["semscore"]["point"], "sem_mean": r["semscore"]["boot_mean"],
                "sem_std": r["semscore"]["boot_std"], "sem_ci_lo": r["semscore"]["ci_lo"], "sem_ci_hi": r["semscore"]["ci_hi"],
                "n_boot": r.get("n_boot", 0), "seed": r.get("seed", BOOT_SEED),
                "cells": ",".join(row["cells"]),
            })


def phase_bootstrap(rows: list[dict]) -> None:
    log_message(f"\n===== PHASE B: bootstrap ({len(rows)} candidate rows) =====")
    results = _load_or_init_results()
    for row in rows:
        rid = row["row_id"]
        if ONLY_ROWS and rid not in ONLY_ROWS:
            continue
        if rid in results and not FORCE_REBOOT:
            log_message(f"[skip] row {rid}: already in results JSON; set FORCE_REBOOT=1 to redo")
            continue
        missing = [c for c in row["cells"] if not os.path.isfile(os.path.join(PRED_DIR, f"{c}.jsonl"))]
        if missing:
            log_message(f"[skip] row {rid}: missing cell JSONLs: {missing}")
            continue
        refs, preds, sem = [], [], []
        for c in row["cells"]:
            d = load_predictions_jsonl(c)
            refs.extend(d["ref"])
            preds.extend(d["pred"])
            sem.extend(d["sem"])
        log_message(f"--- bootstrap row {rid} (n={len(refs)}) cells={row['cells']}")
        results[rid] = bootstrap_row(refs, preds, sem, n_boot=N_BOOT, seed=BOOT_SEED)
        results[rid]["model"] = row["model"]
        results[rid]["stage"] = row["stage"]
        results[rid]["subset"] = row["subset"]
        results[rid]["cells"] = row["cells"]
        _save_results(results)
        w = results[rid]["wer"]
        log_message(f"    WER point={w['point']:.2f}  mean={w['boot_mean']:.2f}  "
                    f"±{w['boot_std']:.2f}  95% CI [{w['ci_lo']:.2f},{w['ci_hi']:.2f}]")
    _write_csv(results, rows)
    log_message(f"\nCSV written: {RESULTS_CSV}")
    log_message(f"JSON written: {RESULTS_JSON}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_message(f"\n{'='*70}")
    log_message(f"Table I bootstrap evaluator — {datetime.datetime.now().isoformat(timespec='seconds')}")
    log_message(f"ASR_BASE_DIR={BASE}")
    log_message(f"PHASE={PHASE}  N_BOOT={N_BOOT}  BOOT_SEED={BOOT_SEED}")
    log_message(f"ONLY_CELLS={sorted(ONLY_CELLS) if ONLY_CELLS else 'ALL'}")
    log_message(f"ONLY_ROWS={sorted(ONLY_ROWS) if ONLY_ROWS else 'ALL'}")
    log_message(f"FORCE_REDECODE={FORCE_REDECODE}  FORCE_REBOOT={FORCE_REBOOT}")
    log_message(f"Test sets:")
    log_message(f"  EN mono 80-mel   : {EN_TEST_80MEL}")
    log_message(f"  DE mono 80-mel   : {DE_TEST_80MEL}")
    log_message(f"  EN mono 128-mel  : {EN_TEST_128MEL}")
    log_message(f"  DE mono 128-mel  : {DE_TEST_128MEL}")
    log_message(f"  ML combined 80   : {ML_TEST_80MEL}")
    log_message(f"  ML combined 128  : {ML_TEST_128MEL}")

    cells = build_decode_cells()
    rows = build_result_rows()
    log_message(f"Defined: {len(cells)} decode cells, {len(rows)} result rows")

    if PHASE in ("decode", "all"):
        phase_decode(cells)
    if PHASE in ("bootstrap", "all"):
        phase_bootstrap(rows)
    log_message("\nDone.")


if __name__ == "__main__":
    main()
