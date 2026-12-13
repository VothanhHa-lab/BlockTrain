# Pre-registration: detection of unseen sensor-fault types with uncertainty as evidence

- Written on 2026-12-12 (Asia/Ho_Chi_Minh), **before** any run of this experiment. Its SHA-256 is recorded in `PREREG_unseen_faults.sha256`.
- Approved by: PGS.TS. Võ Thanh Hà, on 12/12/2026 at 09:56 (in chat: "Đồng ý").
- The analysis is fixed by this document. Any later change is reported as a deviation, with its date and reason, in `DEVIATIONS.md`.

## 1. Question
A detector is trained on two corruption types: value noise and a missing block. These are the types used in the BlockTrain study. When the detector meets sensor-fault types it never saw in training, does using Monte Carlo (MC) dropout uncertainty **as evidence** improve detection over the deterministic detector and over simple non-deep baselines?

## 2. Data and split (unchanged from the BlockTrain protocol)
- **Primary:** LifeSnaps v4, Zenodo DOI 10.5281/zenodo.7229547. 71 participants, Fitbit Sense. Four channels on a 3-min grid (heart rate, steps, calories, distance), built by `lifesnaps_to_blocktrain.py` with its default options.
- **Replication:** the Garmin file of 13 participants (spo2, stress, energy, breaths).
- **Participant split:** `pipeline.make_participant_split`. LifeSnaps is split 70/15/15 by participant; Garmin 9/2/2 with seed 2026.
- **Windows:** T = 60 steps, same validity rules as `pipeline.py`.
- **Seeds:** 201, 202, 203, 204, 205. These are new seeds, never used before.
- **Sample sizes:** n_train = 20000 and n_val = 2000, with labels balanced and the corruptions identical to `pipeline.corrupt_window` (value noise or missing block).
- **Test base set:** n = 4000 windows from the test participants, half labelled 0 (clean) and half labelled 1. The same base windows and the same labels are used for every fault type, so the clean half is identical across the tests.

## 3. Unseen fault types (applied only to label-1 test windows, in raw units, before imputation)
For each label-1 window, one fault is applied to one channel over one contiguous segment:
- the segment length L is drawn from U{10..30} and its start from U{0..T−L};
- the channel is drawn uniformly among the channels with at least 5 observed steps in the window;
- the draw (channel and segment) is repeated up to 50 times until the fault changes at least one observed value by more than 1e-9; the number of values changed is recorded.

The four faults are:
1. **stuck**: every observed value in the segment is set to the first observed value in the segment.
2. **drift**: a linear ramp from 0 to s·2·σ_j is added over the segment, with s = ±1 at random; values are then clipped to the training [min, max] of the channel.
3. **spike**: k = min(3, n_obs) observed steps in the segment, chosen at random, each get s·4·σ_j added (s = ±1 at random per step); values are then clipped to the training [min, max].
4. **floor** (saturation at the lower bound): every observed value in the segment is set to the training minimum of the channel.

σ_j, min_j and max_j are the raw statistics of the training participants (`Preprocessor`). Masks are not changed, so no fault creates missing values.

A **seen** test set (value noise or missing block, as in training) is built from the same base windows as a reference.

## 4. Detectors (all trained or fitted on train/validation data only; no test data and no unseen faults)
- **M** is the `cnn_bigru_att` model, trained as in `signed_gate.py` (batch 32, up to 100 epochs, early stopping with patience 10, `tf.keras.utils.set_random_seed(seed)`).
- One MC pass (K = 10, dropout on, BatchNorm in inference mode, `tf.random.set_seed(7000+seed)`) gives:
  - p^(k), the per-pass probability, and p̄, their mean;
  - the per-step representation variance v_t = Σ_k ‖z^(k)_t − z̄_t‖² / (K−1).

The detectors compared are:
1. **det**: deterministic probability from M.
2. **mc**: p̄ (no gate).
3. **uatt**: original U-Attention, α(1−u) with min–max normalised u, MC mean probability.
4. **UE (uncertainty as evidence; the proposed method).**
   - Features: logit(clip(p̄, 1e-6, 1−1e-6)); log(mean_t v_t + 1e-8); log(max_t v_t + 1e-8); the predictive entropy H(p̄); log(Var_k p^(k) + 1e-8).
   - Model: features standardised, then logistic regression (sklearn, L2, C = 1.0, lbfgs, max_iter = 1000), **fitted on the validation set**, which contains seen corruptions only.
   - Score: the predicted probability.
5. **UE-var (secondary, unsupervised):** log(mean_t v_t + 1e-8).
6. **RULES (baseline, no fitting on faults).**
   - Per channel, computed on raw observed values: longest run of identical consecutive observed values divided by T; maximum |Δ| between consecutive observed values divided by σ_j; maximum |x − mean_j| divided by σ_j; 1 − observed fraction.
   - Each of these 16 features is standardised by its mean and SD over the clean validation windows.
   - Score: the maximum standardised feature.
7. **IF (baseline):** IsolationForest (200 trees, random_state = seed) on the 16 RULES features plus the per-channel mean and SD of the observed values (24 features). It is fitted on up to 10000 clean training windows. Score: −score_samples.
8. **FEAT-LR (baseline, fair supervised comparator to UE):** logistic regression on the same 24 features, standardised, fitted on the validation set.

## 5. Endpoints and decision rules
- **Primary endpoint:** for each seed, the mean AUROC over the four unseen-fault test sets of LifeSnaps.
- **Decision rule:** a comparison counts as "A better than B" only if the mean paired difference is greater than 0 **and** A is better in all 5 of 5 seeds. With 5 seeds this is equivalent to an exact one-sided Wilcoxon signed-rank p of 0.031; that p is reported.

Hypotheses:
- **H1 (primary):** UE is better than det.
- **H1b (claim of a winning method):** UE is better than each of RULES, IF and FEAT-LR. H1b is supported only if all three comparisons pass.
- **H2:** uatt is **not** better than mc, i.e. the rule above is not met for uatt − mc.

Secondary analyses (reported in full, without decision rules):
- AUROC for each fault;
- AUPRC;
- the seen test set;
- the Garmin replication with the same seeds and rules;
- per-participant AUROC for UE and det.

## 6. Reporting
All detectors, all faults, all seeds and both datasets are reported whatever the outcome. If H1 or H1b fails, the failure is reported as such. Nothing is re-run with other faults, parameters or seeds in order to change the outcome.

## 7. Not included (decided before running)
The check on natural missing-step gaps in LifeSnaps is not used as a test. The input carries the observation masks, so a natural gap is visible directly and the test would be trivial.
