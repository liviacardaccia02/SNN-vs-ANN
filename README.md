# SNN-vs-ANN

**Time-Step Efficiency of Hybrid Conversion-and-Fine-Tuning versus Direct
Surrogate-Gradient Training for Spiking Neural Networks on Event-Based Data**
— KTH II2202 (Research Methodology and Scientific Writing, Autumn 2026), Livia Cardaccia & Tytus Felbor.

> **Status: experiments completed; final report submitted (December 2026).**
> The main experiment (protocol P2, 3 seeds × T ∈ {1, 2, 3, 6, 12, 24}) and a follow-up
> experiment (T ∈ {1, 3, 6, 12}, up to 60 epochs, two hybrid fine-tuning learning rates)
> have been run, and their raw results and analyses are in `results/`.
> All methodological decisions, with rationale and evidence, are in
> [`docs/DECISIONS.md`](docs/DECISIONS.md) and
> [`docs/IMPLEMENTATION_DECISIONS.md`](docs/IMPLEMENTATION_DECISIONS.md).
> Concepts explained for newcomers: [`docs/PRIMER.md`](docs/PRIMER.md).

## What this project asks

Does a **hybrid pipeline** (ANN pre-training → ANN-to-SNN conversion → surrogate-gradient
(SG) fine-tuning) reach an accuracy within 2 percentage points of the ANN baseline at a
smaller minimum number of simulation time-steps **T** than **direct SG training** from
scratch, on event-based N-MNIST?

- **Primary outcome:** per seed, the smallest tested T at which SNN test accuracy is at least
  (ANN test accuracy − 2 pp).
- **Secondary outcomes:** accuracy at each T, training cost (sample-time-steps, wall-clock),
  and inference cost (synaptic operations, illustrative energy estimate).
- **Protocol P2 (chosen):** each SNN is trained **and** evaluated at the same T.
  Protocol P1 (train once at T = 24, evaluate at shorter horizons) was only used in the pilot
  and was dropped by a pre-defined decision rule (see D-A and D-I in `docs/DECISIONS.md`).

## Headline results (see the final report for details and caveats)

| | |
|---|---|
| Primary outcome | Both methods qualify at **T = 1 for every seed**. This is a tie caused by a floor effect: the 2 pp criterion is too permissive for a dataset that can be classified from a single time bin. It does not show the methods are equally time-step efficient. |
| Accuracy (main experiment, mean over 3 seeds) | Direct SG 97.7 % (T = 1) → 99.2 % (T = 12); hybrid 95.9 % (T = 1) → 98.1 % (T = 24). Direct SG is 1.0–1.8 pp more accurate at every T and in all seeds. |
| Conversion | The strict fidelity gate failed in all 18 hybrid runs; the sanity gate passed in all 18. Fine-tuning recovers much, not all, of the loss. |
| Cost | Hybrid training cost is higher at 5 of 6 T when the full ANN pre-training cost is charged to every T (4 of 6 if amortised over the six T; fine-tuning alone is not higher). Direct SG uses fewer inference SynOps at every T (35.9 M vs 66.2 M at T = 24). |
| Follow-up | Longer training (≤ 60 epochs) changes mean accuracy by ≤ 0.5 pp and leaves the primary outcome unchanged. Using the same fine-tuning learning rate as direct SG (1e-3) raises hybrid accuracy by 0.6–0.8 pp and shrinks the gap to 0.1–0.3 pp at T ≥ 3 (not distinguishable from zero with 3 seeds); direct SG stays 0.8 pp ahead at T = 1. |

**Main limitations:** three seeds, one near-saturated and weakly temporal dataset, one small
architecture, method-specific initialisation, protocol P2 only, an exploratory and partial
follow-up, and limited compute (Colab T4; about 27.5 GPU hours for the main experiment and
about 24 hours of summed wall-clock time for the follow-up).

## Data representations

| Level | Shape | Defined in | Temporal order |
|---|---|---|---|
| Original event stream `e_i = (x_i, y_i, t_i, p_i)` | `[N]` structured array | Tonic decoding of the original `.bin` files | yes (µs timestamps) |
| Binned sequence — **SNN input** | `[T, 2, 34, 34]` (batched `[T, B, 2, 34, 34]`); reference T = 24 | `src/data/transforms.py::events_to_temporal_frames` | yes |
| Aggregate — **ANN input** | `[2, 34, 34]` = **mean** over the 24 bins | `temporal_to_aggregate(..., "mean")` | no (removed on purpose) |

Both model inputs come from the same recordings, split and binning (tested).
Channel 0 = OFF (p = 0), channel 1 = ON (p = 1), following the dataset's
bit-23 polarity definition (decision D-P).

### Verified properties of N-MNIST (Tonic 1.7.0)

- dtype `[('x','<i8'),('y','<i8'),('t','<i8'),('p','<i8')]`; x, y ∈ [0, 33]; p ∈ {0, 1}.
- `t` is in integer **microseconds** and non-decreasing within each file.
  Recordings last ≈ 297–336 ms (three ≈ 105-ms saccades).
- Train split: 27 of 250 316 228 events (in 24 of 60 000 recordings) occur at t ≥ 315 ms.
  Test split: 155 of 42 036 067.
- Event rate rises in bursts mid-saccade and drops in lulls at the turn-arounds
  (`results/event_pipeline_smoke/temporal_bins_sample.png`).

### Temporal binning (deterministic, integer arithmetic)

- **Window.** Every recording uses the same fixed window `[0, 315 000)` µs. For T bins,
  `bin(t) = floor(t · T / 315 000)`; for T = 24 the bins are 13 125 µs wide. For T divisible by
  three, the 105-ms and 210-ms saccade boundaries fall exactly on bin edges (D-G); at T = 2 one
  edge falls inside the middle saccade.
- **Out-of-window events.** Events at t ≥ 315 ms are **dropped and counted**. For every
  recording, binned + dropped = original is checked.
- **Bin values.** Each bin holds raw event counts. There is no per-bin or per-sample
  normalisation. Empty bins stay zero and are reported.
- **Validation.** Invalid coordinates, polarities or timestamps raise an error. Binning
  uses timestamps only, so the order of events in the input array does not matter.
- **No disk cache.** Any future cache must be keyed by `preprocessing_signature(cfg)`.

### Train / validation / test split

The official training set (60 000 recordings) is split 80/20 into 48 000 training and
12 000 validation recordings with a fixed split seed (42). The official test set (10 000
recordings) is used only for final evaluation and for the ANN-relative accuracy threshold.
The split is identical for all experiment seeds (0, 1, 2).

### Evaluation at a different inference T (protocol P1, pilot only)

Used only in the pilot, to test whether a network trained at T = 24 can be evaluated at
other horizons.

- For each evaluation T, the **same 315-ms window** of the same recordings is re-binned
  into T bins and counts are multiplied by T / 24, so the per-step input matches training.
  Loaders come from `make_eval_loaders_by_T`.
- Every T sees all events; coarse bins equal sums of the fine bins exactly (tested).
- In the pilot at T = 3, direct SG reached 15.3 % under P1 but 98.8 % under P2 (hybrid:
  91.7 % and 97.7 %), so P2 was selected (D-A, D-I).

## Models

- **Architecture.** Conv(2→32, 3×3)–ReLU/LIF–AvgPool(2)–Conv(32→64, 3×3)–ReLU/LIF–AvgPool(2)–FC(4096→256)–ReLU/LIF–FC(256→10),
  about 1.07 M parameters. The ANN and SNN are matched. Average pooling is used because it
  is a fixed linear operation that carries over to spike rates.
- **Neuron model.** LIF, τ = 2, θ = 1, soft reset, decay input, detached reset, ATan surrogate
  gradient, SpikingJelly multi-step mode.
- **Readout.** Output = mean of FC2 over T.
- **State handling.** Membrane state carries across the bins of one recording.
  `functional.reset_net` clears it before every batch (tested).
- **Method A (direct SG).** Adam, learning rate 1e-3, from scratch, with firing-rate-calibrated
  initialisation (D-F): per-layer gains bring every LIF layer to a 5 % firing rate at
  initialisation (the 5 % target was chosen from {1, 2, 5, 10, 20} % by a small validation sweep).
- **Method B (hybrid).** Steps:
  1. Train the ANN on the mean-over-24-bins input (one ANN per seed, reused at every T).
  2. Convert with layer-wise normalisation (99th percentile of activations) and an affine LIF
     input map `(c, k)` refined per layer on training data and per T (D-B); the first
     convolution is rescaled by T / 24.
  3. Run the **conversion-fidelity gate** on the validation split.
  4. Fine-tune with SG (Adam, learning rate 1e-4 in the main experiment).

  The gate is staged (default `conversion_gate="staged"`):
  - the strict criteria (within 2 pp of the ANN, ≥ 90 % prediction agreement) are always
    checked and recorded;
  - if they fail, fine-tuning proceeds only if the converted SNN keeps at least half of
    the ANN's above-chance accuracy (sanity gate);
  - otherwise the hybrid arm is refused.
- **Common training settings.** Batch size 128, weight decay 1e-4, cosine schedule, gradient
  clipping 1.0, early stopping on validation accuracy (patience 7), at most 30 epochs
  (60 in the follow-up). These were inherited from the initial protocol (v1.0) and were not
  tuned per method.
- **Cost accounting.** Training cost is counted in sample-time-steps (D-E); inference cost in
  synaptic operations (SynOps, D-H), plus an illustrative 45-nm energy estimate that is not a
  hardware measurement.

## Reproducing the experiments

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python -c "import tonic; tonic.datasets.NMNIST('./data', train=False); tonic.datasets.NMNIST('./data', train=True)"
python -m pytest tests/ -q                                  # unit + real-data tests
python scripts/test_event_pipeline.py                       # pipeline smoke test
python scripts/check_conversion_and_init.py --skip-f        # conversion gate diagnostic (B)
python scripts/check_conversion_and_init.py                 # + init comparison (F); slow on CPU
```

**Main experiment** (protocol P2; resumable, a GPU is required in practice; the reported runs used Colab T4):

```bash
# one seed (several seeds can run in parallel sessions into the same output dir)
python scripts/run_main.py --seeds 0 --data-root ./data --output-dir ./results/main
python scripts/run_main.py --seeds 1 --data-root ./data --output-dir ./results/main
python scripts/run_main.py --seeds 2 --data-root ./data --output-dir ./results/main
python scripts/run_main.py --summarize-only --output-dir ./results/main
python scripts/analyze_main.py --results results/main        # -> results/main_analysis/, report/figures/main_*
# quick CPU check of the whole machinery:
python scripts/run_main.py --smoke-test --no-gpu --data-root ./data --output-dir /tmp/main_smoke
```

Colab notebook: `notebooks/03_colab_main.ipynb`.

**Follow-up experiment** (one `--output-dir` per arm; T ∈ {1, 3, 6, 12}, 60-epoch cap):

```bash
python scripts/run_main.py --seeds 0 --t-grid 1 --arms sg     --sg-epochs 60                --data-root ./data --output-dir ./results/followup/sg_lr1e-3_e60
python scripts/run_main.py --seeds 0 --t-grid 1 --arms hybrid --ft-epochs 60 --ft-lr 1e-4   --data-root ./data --output-dir ./results/followup/hyb_lr1e-4_e60
python scripts/run_main.py --seeds 0 --t-grid 1 --arms hybrid --ft-epochs 60 --ft-lr 1e-3   --data-root ./data --output-dir ./results/followup/hyb_lr1e-3_e60
# repeat for --seeds 0 1 2 and --t-grid 3, 6, 12, then:
python scripts/analyze_followup.py --followup-dir results/followup --main-dir results/main
```

Colab notebook: `notebooks/04_colab_followup.ipynb`. The follow-up reuses each seed's ANN from the
main experiment. Pilot: `scripts/run_pilot.py` and `notebooks/02_colab_pilot.ipynb`
(see [`docs/COLAB_PILOT_WALKTHROUGH.md`](docs/COLAB_PILOT_WALKTHROUGH.md)).

**Report figures** produced from the design checks (not from the experiments):
`python scripts/make_report_figures.py`.

## Known limitations and notes

1. **Floor effect.** The primary criterion (ANN test accuracy − 2 pp, fixed in the project
   proposal as a round tolerance, not derived from the literature or pilot data) is met at T = 1
   by both methods, so it cannot discriminate between them. Stricter thresholds are reported
   only as exploratory, post-hoc analyses.
2. **Confounds.** The main comparison compares two complete pipelines that differ in
   initialisation and learning rate (1e-3 vs 1e-4). The follow-up isolates the learning rate;
   initialisation remains confounded with the pipeline.
3. **Test-set use.** The accuracy threshold is defined from the ANN's *test* accuracy (D-C).
   The test set was not used for model, hyperparameter or checkpoint selection.
4. **Statistics.** Three seeds (two degrees of freedom): p-values are indicative only, and
   differences in the second decimal should not be interpreted.
5. **Dependencies.** `spikingjelly==0.0.0.0.14` is pinned; the results were produced on Colab
   (Python 3.13, PyTorch 2.14.1, CUDA 13.0).
6. **Legacy output.** `results/pilot_smoke/` is output of the earlier static-frame protocol (v1.0)
   and is **invalid** (see `results/pilot_smoke/LEGACY_INVALID.md`).

## Repository map

```
docs/DECISIONS.md                 decision log (rationale, evidence, consequences)
docs/IMPLEMENTATION_DECISIONS.md  implementation-level choices and what was inherited vs chosen
docs/PRIMER.md                    concepts and vocabulary, where each number comes from
docs/COLAB_PILOT_WALKTHROUGH.md   how to run and read the pilot
src/config.py                     all settings; validate_config(), preprocessing_signature()
src/data/transforms.py            event validation, timestamp binning, aggregate
src/data/nmnist.py                NMNISTEventDataset, split, make_dataloaders, make_eval_loaders_by_T
src/models/{ann,snn}.py           matched ANN / SNN
src/conversion.py                 conversion (layer-wise norm + LIF input map) and fidelity gate
src/init_calibration.py           firing-rate calibrated initialisation (Method A)
src/trainer.py, src/train_ann.py, src/train_snn.py, src/evaluate.py
scripts/run_main.py               main experiment and follow-up runner (protocol P2)
scripts/analyze_main.py           analysis of the main experiment -> results/main_analysis, report/figures/main_*
scripts/analyze_followup.py       analysis of the follow-up -> results/followup_analysis, report/figures/followup_*
scripts/run_pilot.py              pilot runner
scripts/make_report_figures.py    design/diagnostic figures for the report
scripts/test_event_pipeline.py    real-data pipeline smoke test
scripts/check_conversion_and_init.py  diagnostics for D-B and D-F
scripts/test_snn_smoke.py, scripts/fix_nmnist_testset.py, scripts/fix_bar_chart.py   small helpers
notebooks/                        Colab notebooks (pilot, main experiment, follow-up) and stage-1 data exploration
tests/                            unit + real-data tests
results/main/                     raw main-experiment results (seed00-02, summary.json)
results/main_analysis/            analysis.json and tables.md for the main experiment
results/followup/                 raw follow-up results, one folder per arm
results/followup_analysis/        analysis.json and tables.md for the follow-up
results/pilot_smoke/              v1.0 output, INVALID (see LEGACY_INVALID.md)
report/figures/                   figures used in the report (PDF + PNG)
```

## License

MIT, see [`LICENSE`](LICENSE).
