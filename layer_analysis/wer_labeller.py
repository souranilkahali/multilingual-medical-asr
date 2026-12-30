"""
wer_labeller.py  —  error-predictability probe helper
Compute per-utterance WER for a dataset split using a given checkpoint.
Output is a JSON list cached to disk for probe_panel.build_label_wer().

Usage:
    from layer_analysis.wer_labeller import compute_wer_per_sample, WER_CACHE_DIR

    path = compute_wer_per_sample(model, processor, dataset,
                                  checkpoint_tag="ml_ft",
                                  split="en_test",
                                  language="english")
"""

import os
import json
import torch
import numpy as np
import jiwer

# Caches and outputs default to <repo>/workspace, which Git ignores.
_WORKSPACE = os.path.abspath(os.environ.get("ASR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace")))
WER_CACHE_DIR = os.environ.get("ASR_LAYER_CACHE_DIR",
                               os.path.join(_WORKSPACE, "cache"))


def compute_wer_per_sample(
    model,
    processor,
    dataset,
    checkpoint_tag: str = "default",
    split: str = "test",
    language: str = "english",
    forced_decoder_ids=None,
    batch_size: int = 1,
    indices: list | None = None,
) -> str:
    """
    Run model.generate on every sample in dataset; compute per-utterance WER.

    Saves results to:
        {WER_CACHE_DIR}/wer_{checkpoint_tag}_{split}.json

    Returns the path to the saved JSON file.
    The JSON is a list of dicts:
        {"idx": int, "reference": str, "hypothesis": str, "wer": float}
    """

    os.makedirs(WER_CACHE_DIR, exist_ok=True)
    out_path = os.path.join(WER_CACHE_DIR, f"wer_{checkpoint_tag}_{split}.json")

    if os.path.isfile(out_path):
        print(f"  ✔  WER cache exists: {out_path}")
        return out_path

    # Resolve forced_decoder_ids for the requested language
    if forced_decoder_ids is None:
        try:
            forced_decoder_ids = processor.get_decoder_prompt_ids(
                language=language, task="transcribe"
            )
        except Exception:
            forced_decoder_ids = None

    model.eval()
    device = next(model.parameters()).device
    records = []

    if indices is not None:
        iterable = zip(indices, dataset.select(indices))
    else:
        iterable = enumerate(dataset)

    for idx, sample in iterable:
        try:
            if "input_features" in sample:
                feat = np.array(sample["input_features"], dtype=np.float32)
                t = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)
            else:
                audio  = np.array(sample["audio"]["array"], dtype=np.float32)
                inputs = processor(audio,
                                   sampling_rate=sample["audio"]["sampling_rate"],
                                   return_tensors="pt")
                t = inputs.input_features.to(device)

            reference = sample.get("text", "").strip()

            with torch.no_grad():
                kwargs = dict(input_features=t, max_length=225)
                if forced_decoder_ids:
                    kwargs["forced_decoder_ids"] = forced_decoder_ids
                ids = model.generate(**kwargs)

            hypothesis = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            wer_val = float(jiwer.wer(reference, hypothesis))
        except Exception as e:
            print(f"    ⚠️  Sample {idx} skipped: {e}")
            hypothesis = ""
            wer_val    = 1.0

        records.append({
            "idx":        idx,
            "reference":  reference,
            "hypothesis": hypothesis,
            "wer":        wer_val,
        })

        if (idx + 1) % 50 == 0:
            print(f"    WER computed: {idx + 1}/{len(dataset)}")

    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)

    mean_wer = float(np.mean([r["wer"] for r in records]))
    print(f"  ✅ WER cache saved → {out_path}  (mean WER = {mean_wer:.4f})")
    return out_path
