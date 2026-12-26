# nccl-fabric-readiness-harness

A short NCCL test to run before a training job. It answers: is the GPU network fabric
healthy, and if not, which link or switch is at fault?

A link can be up, at full rate, and still slow. Inventory checks pass it, and the job
then runs at the speed of that link. An all-reduce sweep shows that something is slow
but not what, because every rank waits for the slowest one. This tool times exchanges
between chosen pairs of GPUs, finds the pairs that are slower than others like them, and
works out which component they have in common.

## Quickstart

On every node, with PyTorch for your CUDA version:

```bash
git clone https://github.com/Esoteriikos/nccl-fabric-readiness-harness
cd nccl-fabric-readiness-harness
pip install '.[nccl]'
```

Describe the fabric. Start from a preset (`rail-optimised`, `rail-only`, `fat-tree` or
`small`) and edit it:

```bash
fabricready topology rail-optimised --nodes 4 --gpus-per-node 8 -o fabric.yaml
```

Add a `hosts` map from node name to hostname, and check that `nic_devices` names the NIC
closest to each GPU (`nvidia-smi topo -m` lists them). Then start one process per GPU:

```bash
torchrun --nnodes=4 --nproc-per-node=8 --node-rank=$SLURM_NODEID \
  --master-addr=$HEAD_NODE --master-port=29500 \
  -m fabricready check --topology fabric.yaml --save run.json --json report.json
```

Node 0 prints the report and writes the files. Its `torchrun` exits with 0 only if the
fabric passed, so a job prologue can gate on it. `verdict` in `report.json` is `pass` or
`fail`, and the file is missing if the test itself could not finish. A failing report
looks like this (from the timing model in `tests/`, one NIC link at 80 % of its speed):

```text
FAIL  rail-optimised-4x8

Suspect (low bandwidth):
  n1-gpu3--n1-nic3, n1-nic3, n1-nic3--leaf3 (these cannot be told apart): 6 of 6 pairs across it slow

Static check:
  no problems

Evidence:
  n1-gpu3 to n3-gpu5, 64 MiB: 26% slower than its class (p=3e-15)
  n0-gpu3 to n1-gpu3, 64 MiB: 24% slower than its class (p=1e-14)
  ...
```

Other commands:

- `fabricready analyse run.json` repeats the analysis on a saved run, without GPUs.
- `--max-seconds 10` limits the time for pair tests. A fault that is found and pinned down
  ends the run sooner.
- `--fixed` decides all pairs beforehand, so that every run is alike.
- `--baseline healthy.json`, on `check` and `analyse`, also compares with a saved
  healthy run, which catches a fabric that is slow everywhere.
- `fabricready static --topology fabric.yaml` runs the inventory check on one host.

## Results

Timings come from the fabric model in [`tests/fabric_model.py`](tests/fabric_model.py), and
the times are seconds of its clock: 4 nodes of 4 GPUs, rail-optimised, 200 runs per fault,
with a limit of 2 s for the pair tests. *Static check* is the NIC port state and rate, which is
what `ibstat` shows.

| Fault put into the model | Static check finds it | This tool finds it | Right component first | Mean test time |
|---|---|---|---|---|
| NIC link at 50 % speed, port reports full rate | 0 % | 100 % | 98.5 % | 0.6 s |
| NIC link at 95 % speed, port reports full rate | 0 % | 100 % | 99.5 % | 0.7 s |
| One leaf-to-spine link at 50 % speed | 0 % | 100 % | 99 % | 0.6 s |
| 10 % of a leaf's uplink bandwidth taken | 0 % | 100 % | 99.5 % | 0.3 s |
| NIC link with a 10 % chance of a retransmit per 64 MiB | 0 % | 100 % | 95.5 % | 1.0 s |
| NIC cabled to the wrong leaf | 0 % | 100 % | 98.5 % | 0.5 s |

On healthy runs of the same model it raised 12 alarms in 2,000, within its budget of 1 %.

**What follow-up saves.** The same analysis, on a schedule decided beforehand (`--fixed`) and
with rounds chosen as the results come in:

- The 10 faults that both find in every run take 0.3 to 0.9 s with follow-up, and 1.7 to
  2.6 s on the fixed schedule of 40 repeats.
- A NIC link with a 5 % chance of a retransmit per 64 MiB is found in 97.5 % of runs in 2.7 s
  with follow-up, and in 88 % in 3.4 s on a fixed schedule of 80 repeats.

**At 1,024 GPUs**, on 4 threads of an AMD EPYC 7763, planning the first pass takes 0.3 s, no
follow-up decision takes more than 1.7 s, and the final analysis of up to 183,360 samples
takes at most 1.6 s. The one slow NIC put into the model is named, at 50 % and at 95 % speed.
The rows are in [`results/analysis-load.csv`](results/analysis-load.csv), from
`uv run python tests/load.py results/analysis-load.csv`.

All 17 faults and 7 schedules are in
[`results/generated-timings.csv`](results/generated-timings.csv), from the
[`rates`](.github/workflows/rates.yml) workflow or by hand:

```bash
uv run python tests/sweep.py run part.csv
uv run python tests/sweep.py merge results/generated-timings.csv part.csv
```

[`docs/gpu-runbook.md`](docs/gpu-runbook.md) has the commands that put faults on a real
cluster and compare this tool with `all_reduce_perf`.

## Design

The hard part is twofold: telling a slow link from ordinary variance with a few dozen
samples per pair, and naming one component when every pair crosses several.

**Rounds that do not disturb each other.** Pairs run at the same time only if they share
neither a GPU nor the uplinks of a leaf. Two pairs hashed onto one uplink would each see
half the bandwidth and look like a fault on a healthy fabric. The list of rounds is repeated
as a whole, so a burst of noise costs each pair one sample instead of costing one pair all
of its samples.

**PXN is off during the test.** With it on, NCCL carries cross-rail traffic over NVLink to
the GPU on the destination rail, and the spine switches are never tested. Set
`NCCL_PXN_DISABLE=0` to override this.

**Three tests, one budget.** The first asks whether a pair is slower than the spread of
healthy pairs explains. The second asks the same of the mean over all pairs that cross a
component, where the harmless differences between pairs average out. The third finds lost
packets and flapping links, which leave the median alone, by pooling samples far above their
pair's median. The spread is measured in the same run, on the faster half of the pairs, so
the tolerance adapts to the fabric. A healthy fabric fails the pair tests with a chance of at
most about 1 % (`--budget`).

**Likelihood instead of counting.** For each component, the analysis computes how likely
the observed slowdowns are if that component were at fault. Endpoints do not know which
spine their traffic takes, so a component counts by the share of equal-cost paths that
cross it. Components that fit equally well are reported together.

**The next rounds go where they tell most.** After a short first pass, each batch of rounds is
chosen from the results so far. Pairs are ranked by how much one look at them would tell the
suspects apart, and unused pairs from the whole fabric run alongside at no cost in time.
Pairs that were very slow run again one at a time, which clears those that only shared a
round with a miscabled NIC. Most of the error budget is kept for the last look at the data.

Rejected:

- *A rank test on the samples of each pair.* Healthy pairs differ by a percent or two, and
  with enough samples every one of them is significant. It broke the false-positive budget
  as soon as healthy pairs differed by 2 %.
- *Ranking components by the share of slow pairs.* A bad uplink slows only the pairs routed
  over it, and this score cannot weigh that against a switch that all of them cross.
- *Localising from all-reduce.* Every rank reports the same time.

[`docs/writeup.md`](docs/writeup.md) has the references, what was rejected and the full
results, and [`results/`](results/) the raw numbers.

## Resume names

This project appears in applications as Fabric Readiness Harness and Fabric Replay Bench.

## Licence

MIT, see [`LICENSE`](LICENSE).
