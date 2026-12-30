<p align="center"><img src="assets/banner.svg" alt="Understanding Multilingual Medical ASR Adaptation Through Layer-Wise Analysis. The chart shows drift per encoder layer, which is largest in the last layer." width="100%"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.18825"><img src="https://img.shields.io/badge/arXiv-2608.18825-b31b1b" alt="arXiv 2608.18825"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C" alt="PyTorch 2.6.0">
  <img src="https://img.shields.io/badge/Transformers-5.3.0-FFD21E" alt="Transformers 5.3.0">
</p>

<p align="center">
  Souranil Kahali<sup>1⋆</sup>, Rituparna Bose<sup>1⋆</sup>, Abner Hernandez<sup>1</sup>, Tomas Arias-Vergara<sup>1</sup>, Andreas Maier<sup>1</sup>, Ning Ma<sup>2</sup>, Paula A. Perez-Toro<sup>1,3</sup><br>
  <sub><sup>1</sup> Pattern Recognition Lab, FAU Erlangen-Nürnberg · <sup>2</sup> School of Computer Science, University of Sheffield · <sup>3</sup> Chair for AI in Healthcare and Medicine, TU Munich</sub>
</p>

Fine-tuning Whisper on medical speech lowers its word error rate (WER). This project also asks what happens inside the model. We adapt four Whisper sizes to English and German medical speech, then follow Whisper-Small layer by layer through two stages of training.

This is the research implementation accompanying our [arXiv preprint](https://arxiv.org/abs/2608.18825), with updated results. [Results and the preprint](#results-and-the-preprint) explains what changed.

**Contents:** [Findings](#findings) · [Quick start](#quick-start) · [Reproducing the results](#reproducing-the-results) · [Data and models](#data-and-models) · [Limitations](#limitations) · [Citation](#citation)

## What is new

- **One comparison across scales.** Zero-shot, monolingual, two-stage and direct multilingual training, for Whisper Base, Small, Medium and Large-v3.
- **A matched control for drift.** Whisper-Small is also fine-tuned on general English with the same number of utterances and steps. This helps separate the effects of any fine-tuning from those of the medical data.
- **Medical vocabulary.** Term-level recall shows whether fine-tuning helps on the words that matter to the domain, beyond overall WER.
- **Layer-wise analysis along the training path.** Drift and probes cover every encoder layer, before and after each stage.

<p align="center"><img src="assets/framework.svg" alt="Study framework: three speech corpora, the adaptation strategies, and the three analyses." width="100%"></p>

## Findings

### The best strategy depends on model size and language

Normalized WER in %, lower is better. Bold marks the lowest value in each block.

| | Model | Zero-shot | Monolingual | Two-stage | Direct |
|---|---|---:|---:|---:|---:|
| **English** | Base | 11.98 | 8.59 | 7.99 | 8.16 |
| | Small | 8.25 | 6.25 | 5.38 | 4.60 |
| | Medium | 7.64 | **4.51** | 4.86 | 4.77 |
| | Large-v3 | 7.03 | 6.16 | 5.82 | 6.51 |
| **German** | Base | 57.64 | 54.82 | 54.72 | 56.96 |
| | Small | 46.74 | 54.04 | 48.00 | 46.84 |
| | Medium | 55.40 | 42.65 | 44.69 | 43.14 |
| | Large-v3 | **40.21** | 40.99 | 40.41 | 40.31 |
| **Combined** | Base | 33.50 | – | 30.01 | 31.16 |
| | Small | 26.39 | – | 25.47 | 24.51 |
| | Medium | 30.15 | – | 23.63 | 22.85 |
| | Large-v3 | 22.67 | – | **22.12** | 22.44 |

English-only Medium has the lowest English WER, and two-stage Large-v3 the lowest combined WER. The test sets are small (104 English and 38 German utterances) and many confidence intervals overlap, including those of the three Large-v3 combined results. All intervals are in [`results/`](results/table1_bootstrap_normalized_results.json).

### Medical vocabulary is recognized more reliably

For Whisper-Small, recall of medical-domain terms rises from 88.27% to 95.06% after English fine-tuning (162 occurrences). The terms were selected by how typical they are of the corpus. They are not a curated clinical lexicon.

### Medical and general fine-tuning differ mainly in the upper layers

<p align="center"><img src="assets/fig2_drift.svg" alt="Cosine similarity and linear CKA per encoder layer for medical fine-tuning, general fine-tuning and multilingual continuation." width="90%"></p>

Medical and general fine-tuning move the lower and middle layers by similar amounts. They separate near the top: cosine similarity to the pretrained model at layer 12 is 0.890 after medical and 0.907 after general fine-tuning. Continuing with English and German then changes little (cosine at least 0.987 in every layer).

### Domain and language stay easy to read out

<p align="center"><img src="assets/fig1_probes.svg" alt="Probe macro-F1 per encoder layer for domain, language and recognition error." width="100%"></p>

Domain and language probes stay above 0.98 macro-F1 in every layer and at every stage. The corpora also differ in speakers and recording conditions, so these scores do not isolate medical content or language alone.

A third probe looks at how well encoder states separate low-WER from high-WER utterances. On average its score is lower after adaptation, but individual layers and the difference between the two fine-tuned models depend on how the classes are defined. The [technical note](results/TECHNICAL_NOTE.md#error-predictability-probe) has the values and a sensitivity analysis.

<sub>Both figures are drawn from the saved results in <code>results/</code>.</sub>

### What this suggests

WER alone does not show how adaptation changed a model. The drift pattern makes training only the upper layers a reasonable idea to test, but we have not tested it.

## Quick start

This checks the result files against the reported values and redraws both figures. It needs no GPU, audio or model download.

```bash
git clone https://github.com/souranilkahali/multilingual-medical-asr.git
cd multilingual-medical-asr
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.3 scipy==1.17.1 scikit-learn==1.8.0 matplotlib==3.10.8 seaborn==0.13.2

python -m unittest discover tests            # result files against the reported tables
python -m evaluation.wer_from_counts         # English WER and confidence intervals
python -m layer_analysis.build_fig1_probes   # figures go to workspace/figures/
python -m layer_analysis.build_fig2_drift
```

## Reproducing the results

For anything beyond the quick start, run `pip install -r requirements.txt`. Run every command from the repository root. Data and outputs go to `workspace/`, which Git ignores; set `ASR_BASE_DIR` to use another folder. Each script lists its settings at the top of the file.

| Level | What it covers | Needs | Status for v0.1.0 |
|---|---|---|---|
| 1 | Checking the reported values, drawing both figures | This repository | Regenerated from saved results |
| 2 | English WER and confidence intervals | This repository | Recomputed from error counts |
| 3 | Transcript scoring, term recall, drift, probes | Private transcripts and model states | Rerun; the error probe is sensitive to label definition |
| 4 | Decoding the fine-tuned models | Checkpoints, test audio, GPU | Rerun with the original scripts |
| 5 | Training, zero-shot decoding, probe-state extraction | Audio, GPU | Not rerun |

The [technical note](results/TECHNICAL_NOTE.md) gives the outcome of each step.

<details>
<summary><b>Commands for levels 3 to 5</b></summary>

**English data and training.** Download the Kaggle dataset, then:

```bash
export KAGGLE_MEDICAL_DATA_ROOT=/path/to/medical_speech_transcription_intent
SKIP_ENGLISH_TRAINING=1 python -m training.whisper_finetune   # build the data only
python -m training.whisper_finetune                           # Whisper-Small by default
```

Set `WHISPER_BASE_MODEL_ID` for another size. Large-v3 uses 128 mel bins, so give it separate `PROCESSED_TRAIN_DIR`, `PROCESSED_VAL_DIR` and `PROCESSED_TEST_DIR` folders, and set `WHISPER_USE_BF16=1`. [`training/example_job.slurm`](training/example_job.slurm) is a cluster template.

**German and multilingual training.** The German corpus is not public. [`data_prep/german_data_prep.py`](data_prep/german_data_prep.py) has functions to build the same dataset layout from your own recordings.

```bash
python -m training.whisper_finetune_german_only
WHISPER_ENGLISH_CHECKPOINT=/path/to/english/checkpoint-400 python -m training.multilingual_fine_tuning_whisper
python -m training.multilingual_fine_tuning_whisper_direct_model
```

**General-English control**

```bash
python -m data_prep.prepare_general_ft_dataset
python -m training.whisper_finetune_general_control
```

**Evaluation.** Set the checkpoint variables listed at the top of `evaluate_table1_bootstrap.py`. Models without a path are skipped.

```bash
PHASE=decode python -m evaluation.evaluate_table1_bootstrap
python -m evaluation.evaluate_table1_bootstrap_normalized
python -m evaluation.medical_term_error_analysis
```

**Layer analysis** (Whisper-Small)

```bash
python -m layer_analysis.prepare_general_contrast
python -m layer_analysis.run_probe_bootstrap              # extracts states and runs the probes
python -m layer_analysis.run_normalized_wer_probe_icassp  # error probe with normalized WER
python -m layer_analysis.run_general_drift_control
python -m layer_analysis.recompute_drift_from_cache_icassp
```

</details>

## Data and models

| Resource | Use | Availability |
|---|---|---|
| [Medical Speech, Transcription, and Intent](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent) | English: 997 / 136 / 104 utterances | Public on Kaggle |
| PoCaP corpus (Demir et al., 2022) | German: 86 / 37 / 38 utterances | Not public, to protect patient privacy |
| [LibriSpeech](https://www.openslr.org/12) | General-English control and domain probe | Public |
| 17 fine-tuned checkpoints | All fine-tuned results | On reasonable request, subject to authorization |

[`model_manifest.json`](model_manifest.json) lists each checkpoint's training step, base-model revision and checksum. This repository contains no audio, transcripts or model weights. English error counts are included as plain numbers. German and combined results are included only as summary scores, so they cannot be recomputed from this repository.

## Repository structure

```text
data_prep/        English, German and general-English dataset preparation
training/         Fine-tuning scripts and an example cluster job
evaluation/       Decoding, WER with confidence intervals, medical-term recall
layer_analysis/   Drift, probes and figures
results/          Result files behind the tables and figures, and a technical note
tests/            Checks of the reported values
assets/           Images used on this page
```

## Limitations

- **Little German data.** Training uses 86 utterances from one speaker, and the test set has 38. German results are diagnostics within one corpus.
- **One model size for the layer analysis.** Drift and probes cover Whisper-Small only.
- **The control is not perfect.** It matches model, data size and training steps, but not speakers, content or acoustics. It cannot prove that medical meaning causes the difference.
- **Overlapping samples.** The five seeds each draw 100 of the same 104 English utterances, so they are not independent.
- **Probe labels.** The error probe has few utterances with errors to learn from, so its scores depend on how the classes are built. See the [technical note](results/TECHNICAL_NOTE.md).

## Results and the preprint

Release v0.1.0 reports WER after text normalization. The arXiv preprint (v1, August 2026) reports WER **without** text normalization, so its values are higher. English-only Medium, for example, is 7.72% there and 4.51% here, from the same transcripts. The best combined model also differs: direct Medium in the preprint, two-stage Large-v3 here. The result files contain both scores.

## Citation

```bibtex
@article{kahali2026understanding,
  title   = {Understanding Multilingual Medical {ASR} Adaptation Through Layer-Wise Analysis},
  author  = {Kahali, Souranil and Bose, Rituparna and Hernandez, Abner and Arias-Vergara, Tomas and Maier, Andreas and Ma, Ning and Perez-Toro, Paula Andrea},
  journal = {arXiv preprint arXiv:2608.18825},
  year    = {2026}
}
```

## Contributing and acknowledgements

Souranil Kahali ([@souranilkahali](https://github.com/souranilkahali)) maintains this repository. Please use GitHub issues for questions and corrections, and pull requests for contributions. Do not post patient data or restricted transcripts.

We thank the creators of the Medical Speech, PoCaP and LibriSpeech corpora, and the developers of Whisper, Wav2Vec2, PyTorch, Hugging Face Transformers and scikit-learn. PoCaP was collected with institutional and patient consent, as described by its authors. No new participant data were collected for this work.

A license for the code is pending approval. The datasets and pretrained models keep their own terms.
