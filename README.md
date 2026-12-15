# BlockTrain: uncertainty-gated attention for wearable data-quality detection — code and preregistration

Archived version of this repository (release V1.2.0, Studies 1 to 5): https://doi.org/10.5281/zenodo.25231247


Code, preregistration and per-seed results for the manuscript
"A calibrated hybrid of deep learning and a flat-run rule for detecting unseen sensor faults in wearable time series"
(Vo Thanh Ha, Vo Quang Vinh, Nguyen Duy Trung, Tran Ngoc Tu; submitted to *Physiological Measurement*).

## Contents
| File | Purpose |
|---|---|
| `pipeline.py` | Data loading, participant split, corruption injection, CNN–BiGRU attention model, MC dropout inference. Set `BT_DATASET=lifesnaps` for the data used in the article. |
| `signed_gate.py`, `e2e_uatt.py` | Study 1: signed gate and end-to-end learned gate (seeds 101–105). |
| `unseen_faults.py` | Study 2: preregistered experiment with unseen faults (seeds 201–205). Refuses to run if `PREREG_unseen_faults.md` has been changed. |
| `PREREG_unseen_faults.md`, `PREREG_unseen_faults.sha256` | Preregistration of Study 2 and its SHA-256 hash. |
| `lifesnaps_to_blocktrain.py` | Converts LifeSnaps v4 (`rais_anonymized.zip`, Zenodo 10.5281/zenodo.7229547) into the input format. |
| `lopo.py`, `pipeline_b.py`, `feasibility_targets.py` | Leave-one-participant-out and forecasting analyses (not reported in the manuscript). |
| `kiem_chung_1_seed.py` | Re-runs one seed of Study 2 into a separate folder and compares AUROC with the original run. |
| `results/lifesnaps/signed_gate/` | Study 1 aggregate and per-seed files (summary, paired differences, γ grid and selection, protocol). |
| `hybrid_monitor.py`, `CHAY_HYBRID.command` | Study 3: preregistered hybrid monitor (seeds 301–305). Refuses to run if `PREREG_hybrid_monitor.md` has been changed. |
| `PREREG_hybrid_monitor.md`, `PREREG_hybrid_monitor.sha256` | Preregistration of Study 3 and its SHA-256 hash. |
| `results/lifesnaps/hybrid_monitor/` | Study 3: `hybrid_decisions.txt`, `hybrid_per_seed.csv` and one `log.json` per seed. |
| `results/lifesnaps/unseen_faults/` | Study 2: `unseen_decisions.txt` (preregistered decisions) and one `log.json` per seed (AUROC/AUPRC per fault and model). Per-window scores are not included because they carry participant codes. |
| `study4_cv.py`, `PREREG_study4_cv.md`, `CHAY_STUDY4.command` | Study 4 (preregistration DRAFT, not yet approved or run): participant-level 6-fold cross-validation over all 71 participants, with a deep ensemble (ENS), a convolutional autoencoder (AE) and a revised flat-run rule that ignores runs of zeros (HYBRID_nz). `run` refuses to start until the preregistration is approved and frozen with `freeze`. |
| `chay_so_sanh_R2024a.m`, `ve_so_sanh.py`, `*.command` | MATLAB comparison script, plotting script and macOS launchers. |

## Reproducing
```bash
pip install -r requirements.txt
# LifeSnaps: download rais_anonymized.zip from https://doi.org/10.5281/zenodo.7229547, then
python lifesnaps_to_blocktrain.py --src rais_anonymized.zip
BT_DATASET=lifesnaps python signed_gate.py run --mode seeds && BT_DATASET=lifesnaps python signed_gate.py aggregate --mode seeds
BT_DATASET=lifesnaps python unseen_faults.py run && BT_DATASET=lifesnaps python unseen_faults.py aggregate
```
The preregistration also names a replication cohort of 13 Garmin users. That cohort was withdrawn from the article because ethics approval and documented consent were not available; its data and results are not part of this archive. The code still contains the Garmin options (default `BT_DATASET=garmin`) because it was used unchanged.

## Preregistration note
The preregistration of Study 2 was written and hashed on 12 December 2026 before any run of that experiment, and approved by the corresponding author. It was recorded internally (hash-recorded), not on a public registry; this archive makes the file and its hash public.

## Licence
Code: MIT licence (see LICENSE). LifeSnaps data remain under their original CC BY 4.0 licence.
