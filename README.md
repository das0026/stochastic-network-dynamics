# DynamicAlias

DynamicAlias (DA) draws weighted samples while weights change. This repository
includes DA, the comparison methods, and network simulation programs. Hamsterster
is ready to use; batch scripts, plotting tools, and saved results are left out.

## Build it

Use Linux or WSL on x86-64, with GNU Make, a C compiler, and a C++17 compiler.
The required libraries are included; you do not need Python. From this folder:

```bash
make -j2
```

This builds `samplerCompareRepeated` (sampling), `voterRepeated_bin` (Voter), and
`EGTRepeated_bin` (evolutionary games), using `-O3` and double precision for DA.
Compile on the machine where you will run the programs. For a portable x86-64
build, use `make CPU_TUNING=generic`. `make clean` removes compiled files.

## Try sampling

This runs each of the seven methods once, using generated weights:

```bash
./samplerCompareRepeated \
  --items 10000 --cycles 100 --draws 1000 \
  --updates-per-cycle 1 --batch 1 --update-range 0.5 \
  --init-weights powerlaw --init-power-alpha 3 --init-seed 42 \
  --runs 1 --workers 1 \
  --samplers fenwick,ft,ft_exact,bus,pa,pa_star,alias \
  --output example_output/sampling.csv
```

Each round changes one weight, then draws 1,000 samples with replacement.
Replace `powerlaw` with `normal` or `exponential` to try other initial weights.
In the method list, `alias` means DA, `pa_star` means PA*, and `ft_exact` means
FT*. Output files may call DA `Alias` and FT* `FTExact`.

## Try Voter

This uses Hamsterster for 100 rounds, drawing 1,000 edges and changing one
edge weight per round:

```bash
./voterRepeated_bin \
  --graph data/hamsterster.txt \
  --steps 100 --batch 1000 --runs 1 --workers 1 \
  --samplers fenwick,ft,ft_exact,bus,pa,pa_star,alias \
  --init-strategy ratio:2,1 --edge-prob-mode powerlaw --power-alpha 3 \
  --dynamic-mode weights --dynamic-prob 1 \
  --dynamic-batch-size 1 --dynamic-weight-range 0.5 \
  --voter-workload-mode fixed --rng-seed 42 \
  --summary-csv example_output/voter.csv \
  --per-run-csv example_output/voter_runs.csv
```

`fixed` runs the same number of rounds for every method. Use `simulation`
instead to stop early when all nodes share the same opinion. Opinions update
together after each batch of edge draws.

These are quick checks, not the full paper experiments. Do not start the
sampling program without arguments for a quick check: its defaults are large.

## Output and code

Times are in seconds. Sampling's `cpu_total_mean` covers sampling and updates;
Voter and EGT use `cpu_loop_mean` for the full simulation loop. These times
exclude the initial build; simulation times also exclude graph loading.
`--runs` repeats a run; `--workers` runs independent repeats at the same time,
not one sampler in parallel. Use more than one run for performance comparisons.

- DA: `samplers/samplingDynamicAlias.hpp`; comparison methods: `samplers/`.
- Voter: `voter/`; game model and shared graph reader: `egt/`.
- Random-number generator: `SFMT/`; dataset format and source: [data/README.md](data/README.md).

## Credits and sharing

Third-party notices and available licences are retained; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The dataset has separate
[sharing terms](data/README.md). No new project-wide licence is assigned here.
BUS redistribution permission needs to be confirmed before public release.
