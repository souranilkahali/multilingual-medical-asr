# Technical note: verification and probe sensitivity

This note accompanies release v0.1.0. It records what was rerun for the release and how sensitive the error-predictability probe is to the way its classes are built. The result files hold the original reported results.

## Regenerated and rerun results

**Regenerated from saved results.** The two figures and the comparison with the reported tables read the files in this folder. They confirm that the files match the reported values. They do not repeat the experiments.

**Recomputed or rerun:**

| Step | Input | Outcome |
|---|---|---|
| English WER and confidence intervals | Error counts in this folder | All 18 rows identical |
| Normalized scoring, all 51 rows | Saved transcripts (private) | Identical |
| Medical-term recall, English | Saved transcripts and saved term list (private) | All 16 rows identical |
| Drift | Saved hidden states (private) | Within 1e-5 |
| Domain and language probes | Saved hidden states (private) | Identical to four decimals |
| Error-predictability probe | Saved hidden states and WER labels (private) | Original reported values not reproduced; see below |
| Decoding the fine-tuned models | Checkpoints and test audio (private), original scripts | Base, Small and Medium transcripts identical; Large-v3 WER within 0.4 points |

Training, zero-shot decoding and the extraction of the probe states were not rerun.

## Error-predictability probe

### Original method and reported values

For each checkpoint and seed, 100 English test utterances are ranked by normalized WER. The lowest third is labelled 0 and the highest third 1, with 33 utterances per class.

| | Pretrained | English fine-tuned | Two-stage |
|---|---:|---:|---:|
| Best-layer macro-F1 (layer) | 0.694 ± 0.035 (L3) | 0.623 ± 0.084 (L2) | 0.589 ± 0.066 (L6) |
| Layer-average macro-F1 | 0.629 | 0.584 | 0.554 |

### Why the values depend on the machine

After normalization, 62 to 78 of the 100 utterances have a WER of exactly zero, depending on checkpoint and seed. This has two effects:

- The order of tied utterances is set by `numpy.argsort`, which orders ties differently on different processors. Class membership then changes, although the WER values are the same.
- Fewer than 33 utterances contain errors for the fine-tuned models. The high-WER class therefore includes 3 or 4 error-free utterances for the English model and 9 to 11 for the two-stage model.

A rerun on a different processor gave the same domain and language results. Individual error-probe scores differed by up to 0.26 macro-F1, and the best layers moved. The best-layer values above are therefore not independently verified.

### Sensitivity analysis

The probe was repeated on the same hidden states with two other label definitions, using five random draws for each of the five seeds:

- **Random ties:** the same thirds, with tied utterances ordered at random.
- **Errors vs. no errors:** 22 utterances with WER above zero against 22 with WER of zero.

| Layer-average macro-F1 (range over draws) | Pretrained | English fine-tuned | Two-stage |
|---|---:|---:|---:|
| Random ties | 0.616 (0.602–0.627) | 0.570 (0.555–0.579) | 0.558 (0.539–0.577) |
| Errors vs. no errors | 0.605 (0.592–0.638) | 0.572 (0.516–0.619) | 0.562 (0.552–0.572) |

- The mean falls from pretrained to English to two-stage under both definitions.
- The pretrained model scores above the two-stage model in all 10 draws.
- The full three-step order holds in 4 of 5 draws with random ties and in 1 of 5 with errors vs. no errors. The two fine-tuned models are not reliably separated.
- The best layer changes between draws, from layer 0 to layer 12. No specific peak layer is supported.

The seeds draw 100 of the same 104 utterances, so these ranges are descriptive and not confidence intervals.

## German-only Whisper-Medium

During training, this model's validation WER stayed above 100% (102.3 to 110.8% on 37 utterances). Its test WER is 45.94% without normalization and 42.65% with it (38 utterances). Validation scores are always unnormalized, but normalization alone does not explain the difference. The cause has not been established.
