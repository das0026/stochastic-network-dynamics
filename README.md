# Stochastic network dynamics: dynamic sampling baselines

This repository contains a collection of **dynamic discrete samplers** and their integration into **voter** and **EGT (evolutionary game theory)** simulations. The focus is on repeated experiments with comparable outputs across multiple samplers.

**Primary entry points (maintained):**
- `samplerCompareRepeated.cpp` → `samplerCompareRepeated`
- `voterRepeated.cpp` → `voterRepeated_bin`
- `EGTRepeated.cpp` → `EGTRepeated_bin`

---

## 1. Build

All binaries are standard C++17 builds. Use the commands below from the repo root:

**Sampler benchmark**

```bash
g++ -std=c++17 -O3 -march=native -DNDEBUG -I. samplerCompareRepeated.cpp SFMT/dSFMT/dSFMT.c -o samplerCompareRepeated -pthread
```

**Voter**
```bash
g++ -std=c++17 -O3 -march=native -DNDEBUG -I. voterRepeated.cpp SFMT/dSFMT/dSFMT.c -o voterRepeated_bin -pthread
```

**EGT**
```bash
g++ -std=c++17 -O3 -march=native -DNDEBUG -I. EGTRepeated.cpp egt/alg.cpp egt/configParser.cpp SFMT/dSFMT/dSFMT.c -o EGTRepeated_bin -pthread
```

---

## 2. Sampler Micro-benchmark

```bash
./samplerCompareRepeated \
  --runs 5 --workers 5 \
  --draws 100000 --cycles 1000 --updates-per-cycle 1 --items 100000 \
  --update-range 0.2 --quantize 0 \
  --samplers alias,fenwick,pa,pa_star,bus,ft,ft_exact,rejection \
  --output result/sampling/summary.csv
```

### 2.1 What it does

This program benchmarks **dynamic discrete sampling** on a weight array `w[0..items-1]` under a
repeated **update + sample** workload. For each `run` (and for each sampler), it repeats `cycles`
times:

- Apply `updates-per-cycle` point updates to the weight array (each update can be repeated `batch` times on the same index).
- Draw `draws` samples from the current distribution.

Total operations per run:
- Samples: `cycles * draws`
- Updates: `cycles * updates-per-cycle * batch`

### 2.2 Important CLI flags

Workload size:
- `--items <int>`: number of weights.
- `--cycles <int>`: number of cycles.
- `--draws <int>`: samples per cycle.
- `--updates-per-cycle <int>`: weight updates per cycle.
- `--batch <int>`: repeat the chosen update on the same item `batch` times (default 1).

Update rule:
- `--update-range <double>`: each update adds `delta ~ Uniform[-range, +range]` (clamped at 0).
- `--quantize <double>`: if `>0`, rounds `delta` to a multiple of `quantize` (and forces non-zero).

Update index selection:
- Zipf updates: set `--zipf-s > 0` to sample update indices with probability `~ 1/(i+1)^s`.
- Hotspot updates: otherwise, use `--hot-fraction <0..1>` and `--hot-prob <0..1>` to sample from the first `ceil(hot-fraction * items)` indices with probability `hot-prob` (else uniform).

Initial weights:
- `--init-weights {uniform,normal,zipf,powerlaw,hotspot}`
- `normal`: `--init-mean`, `--init-std`
- `zipf`: `--init-zipf-s`
- `powerlaw`: `--init-power-alpha`, `--init-power-min`, `--init-power-max`
- `hotspot`: `--init-hot-fraction`, `--init-hot-base`, `--init-cold-base`, `--init-jitter`
- `--init-normalize {0,1}`: rescales all weights by a single constant so the mean becomes approximately `init-mean` (this does not change the sampling distribution).

Samplers / parallelism / output:
- `--samplers <list>`: comma list (e.g. `alias,fenwick,pa_star`). If omitted, all supported
  samplers are executed.
- `--runs <int>`: repeated trials.
- `--workers <int>`: parallel threads for runs (threads <= runs).
- `--init-seed <uint64>`: base seed; if 0, uses a timestamp per run.
- `--output <path>`: summary CSV path.

### 2.3 Output format

`--output` writes one row per sampler with the following columns:

`sampler,run_count,total_mean,total_std,sample_mean,sample_std,update_time_mean,update_time_std,attempts_mean,accepted_mean,rejects_mean,rebuilds_mean`

Where `total = sample_time + update_time`. `attempts/accepted/rejects` count internal sampler trials
when available (otherwise they fall back to outer-loop counts).

---

## 3. Voter Repeated Runs

### 3.1 Quick start

```bash
./voterRepeated_bin \
  --graph-type grid --grid-width 50 --grid-height 50 \
  --runs 5 --workers 5 \
  --strategy-count 2 --init-strategy ratio:2,1 \
  --steps 100000 --update-mode ksync --k-sync-events 100 \
  --update-prob 1.0 --edge-prob-mode powerlaw --power-alpha 3.0 \
  --samplers alias,fenwick,rejection-naive,pa,pa_star,bus,ft,ft_exact \
  --dynamic-mode weights --dynamic-prob 1.0 --dynamic-batch-size 1 --dynamic-weight-range 0.5 \
  --summary-csv result/voter/summary.csv \
  --per-run-csv result/voter/per_run.csv
```

### 3.2 Key parameters (Voter)

- `--graph-type {custom,grid,er,ba}` with
  - Grid: `--grid-width`, `--grid-height`
  - ER: `--er-n`, `--er-p` (directed)
  - BA: `--ba-n`, `--ba-m`
  - `--graph-seed`
- `--edge-prob-mode {uniform,source-indegree-inverse,powerlaw}`
  - `--edge-prob-beta <double>`
  - `--power-alpha <double>` (for powerlaw)
- `--update-prob <double>`: per-edge adoption probability (multiplied with edge weight)
- `--dynamic-mode {none,weights,edges,all}` and
  `--dynamic-prob`, `--dynamic-batch-size`, `--dynamic-weight-range`

Outputs:
- `summary_csv`: one row per sampler
- `per_run_csv`: one row per (sampler, run)
---

## 4. EGT Repeated Runs

### 4.1 Quick start

```bash
./EGTRepeated_bin \
  --graph data/facebook.txt \
  --runs 20 --workers 20 \
  --samplers alias,fenwick,pa,pa_star,bus,ft,ft_exact,rejection \
  --beta 0.8 --payoff-matrix "3 0;5 1" \
  --utility-aggregation average --utility-transform none --sigma-rule fermi \
  --update-mode ksync --k-sync-events 10 \
  --max-steps 1000 \
  --summary_csv result/egt/summary.csv \
  --per_run_csv result/egt/per_run.csv
```

### 4.2 Key parameters (EGT)

- `--graph <path>`: load directed influence graph (`u -> v` means **v imitates u**).
- `--samplers <list>`: comma list, e.g. `alias,fenwick,pa,...`
- `--runs`, `--workers`: repeated trials and parallel threads.
- `--update-mode {async,ksync}` + `--k-sync-events K`.
- `--max-steps`: max batch count.
- `--summary_csv`, `--per_run_csv`: output files.

**Payoff & adoption:**
- `--payoff-matrix "a b;c d"` or `--payoff <file>`
- `--beta <double>` or `--beta-mode {fixed,auto}`
- `--utility-aggregation {average,sum}`
- `--utility-transform {none,log1p}`
- `--sigma-rule {fermi,linear,exp,rectifier}`

Outputs:
- `summary_csv`: one row per sampler (means/stds, attempts/accepts/rejects, strategy mean)
- `per_run_csv`: one row per (sampler, run)
---

## 5. Notes

- Graph files: lines starting with `#` are ignored. Edges are directed (`u v` or `u,v`).
- All repeated drivers output CSV for easy aggregation.

---

## 6. License / Citation
This repo aggregates multiple baseline implementations (PA, PA*, BUS, FT, FT*, etc.) and a custom dynamic alias sampler.
Please cite the corresponding papers if you use their algorithms in your work.
