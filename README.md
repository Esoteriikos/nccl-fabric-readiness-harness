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
  n1-gpu3--n1-nic3, n1-nic3, n1-nic3--leaf3 (these cannot be told apart): 7 of 7 pairs across it slow

Static check:
  no problems

Evidence:
  n1-gpu3 to n3-gpu3, 64 MiB: 28% slower than its class (p=1e-28)
  n0-gpu5 to n1-gpu3, 64 MiB: 26% slower than its class (p=1e-27)
  ...
```

Other commands:

- `fabricready analyse run.json` repeats the analysis on a saved run, without GPUs.
- `--baseline healthy.json`, on `check` and `analyse`, also compares with a saved
  healthy run. This is the only way to catch a fabric that is slow everywhere.
- `fabricready static --topology fabric.yaml` runs the inventory check on one host.

## Results

Each row is one fault put on a real cluster, tested three ways. *Static* is the NIC port
state and rate. *nccl-tests* is `all_reduce_perf`. The last columns are this tool.

| Fault | Static finds it | nccl-tests slows down | Detected | Component named | Test length | Hardware | Commit |
|---|---|---|---|---|---|---|---|
| None | | | | | | | |
| One NIC limited to half rate | | | | | | | |
| One leaf's uplinks carrying other traffic | | | | | | | |

Commands per row, with `$RUN` standing for the `torchrun` options above:

```bash
# Every row: static, nccl-tests, this tool
fabricready static --topology fabric.yaml
mpirun -np 32 --hostfile hosts ./all_reduce_perf -b 1M -e 512M -f 8 -g 1
torchrun $RUN -m fabricready check --topology fabric.yaml --json results/<row>.json

# One NIC limited to half rate (RoCE, on one node, before the commands above)
sudo mlnx_qos -i <interface> --ratelimit=200,200,200,200,200,200,200,200

# One leaf's uplinks carrying other traffic (start on spare hosts, crossing that leaf)
ib_write_bw -d <device> --run_infinitely                 # receiver
ib_write_bw -d <device> --run_infinitely <receiver>      # sender
```

## Design

The hard part is twofold: telling a slow link from ordinary variance with a few dozen
samples per pair, and naming one component when every pair crosses several.

**Rounds that do not disturb each other.** Pairs run at the same time only if they share
neither a GPU nor the uplinks of a leaf. Two pairs hashed onto one uplink would each see half the
bandwidth and look like a fault on a healthy fabric. The list of rounds is repeated as a
whole, so a burst of noise costs each pair one sample instead of costing one pair all of
its samples.

**PXN is off during the test.** With it on, NCCL carries cross-rail traffic over NVLink to
the GPU on the destination rail, and the spine switches are never tested. Set
`NCCL_PXN_DISABLE=0` to override this.

**Two tests, one budget.** The first asks whether a pair is slower than the spread of
healthy pairs explains, and by at least 5 %. The spread is measured in the same run, on the
faster half of the pairs, so the tolerance adapts to the fabric. The second finds lost
packets and flapping links, which leave the median alone: samples far above their pair's
median are pooled over all pairs that cross a component and compared with the rest by
Fisher's exact test. Holm's correction covers both, so a healthy fabric fails the pair tests
with a chance of about 1 % (`--budget`).

**Likelihood instead of counting.** For each component, the analysis computes how likely
the observed slow and normal pairs are if that component were at fault. Endpoints do not
know which spine their traffic takes, so a component counts by the share of equal-cost
paths that cross it. Components that fit equally well are reported together.

Rejected:

- *A rank test on the samples of each pair.* Healthy pairs differ by a percent or two, and
  with enough samples every one of them is significant. It broke the false-positive budget
  as soon as healthy pairs differed by 2 %.
- *Ranking components by the share of slow pairs.* A bad uplink slows only the pairs routed
  over it, and this score cannot weigh that against a switch that all of them cross.
- *Localising from all-reduce.* Every rank reports the same time.

`PLAN.md` has the details, the references and the record of decisions.

## Limits

- **One fault at a time.** With two faults the report names the one that explains more.
- **One uplink among several.** Endpoints cannot see routes, so the report names the leaf
  and all of its uplinks that fit, not the single cable.
- **A GPU's NIC, its PCIe link and its cable** are crossed by the same pairs and are
  reported together.
- **Direction.** Pairs exchange data both ways at once, so a fault in one direction is
  found but the direction is not named.
- **A dead link** stops NCCL. The process that waits says which exchange it is stuck in,
  and the job ends on the NCCL timeout without a report.
- **Small slowdowns.** Lasting differences below 5 % are treated as normal, and more if
  healthy pairs on the fabric differ more. On timings generated by the model in `tests/`, a
  NIC link at 93 % of its speed was found in 40 of 40 runs, at 95 % in 32, at 97 % in 1.
- **Rare events in a short test.** On the same timings, a link with a 10 % chance of a
  retransmit per 64 MiB was found in 40 of 40 runs, and with a 5 % chance in 19. Raise
  `--repeats` to look for rarer ones. All rates are in `results/generated-timings.csv`.
- **Static check** covers NIC ports. It does not read switch ports or compare cabling with
  the topology file. An audit with `ibnetdiscover` or LLDP finds wrong cabling with more
  certainty than timings do.
- **Independent samples.** The budget assumes that noise hits pairs independently. Noise
  shared by all pairs of a node, such as a busy CPU, is reported as a fault of that node.

## Resume names

This project appears in applications as Fabric Readiness Harness and Fabric Replay Bench.
