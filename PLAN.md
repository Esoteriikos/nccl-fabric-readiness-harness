# Plan: nccl-fabric-readiness-harness

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** NCCL and RoCE test runner, InfiniBand fault model, link regressions caught against static checks

**Resume names:** Fabric Readiness Harness, Fabric Replay Bench

## The question

Before a training job starts, can a test that runs for a few seconds tell whether the
GPU network fabric is healthy, and if it is not, which link or switch is at fault?

A job that starts on a fabric with one bad link runs at the speed of that link for
hours before anyone notices. The usual answer is to look at the inventory (is every
link up, did it negotiate the expected speed) and then start the job. That misses
links that are up at full speed and still slow.

## The baseline

Static inventory checks, which is what `ibdiagnet`, `ibstat` and `ethtool` give you:
every link is up, every link negotiated the expected speed, and (when a cabling plan
exists) every port's neighbour is the planned one. In this repo the static check reads
the same fields from the topology description, so it catches exactly what those tools
catch: a link that is down, a link that negotiated a lower speed, and a mis-cabled
port when a cabling plan is given. It cannot see a link that is up at full speed and
dropping packets, a link that flaps between probes, or a switch port saturated by
another job.

The second baseline is a plain `nccl-tests` all-reduce sweep: it detects slow fabrics
but every rank sees the same slow time, so it cannot say which link is at fault.

## The hard problem

Two things are hard:

1. **Telling a degraded link from normal variance in a few seconds.** Bandwidth
   measurements on a healthy fabric vary by a few percent run to run, with
   occasional stragglers. A short test gives each rank pair only a handful of
   samples. A threshold tuned by hand either misses mild degradation or fails
   healthy fabrics. The detector needs a statistical test with a stated
   false-positive budget, and the budget has to hold when the test is run across
   many rank pairs at once.

2. **Localising the fault in a multi-tier fabric.** A collective such as all-reduce
   is bottlenecked by its slowest link, so all ranks report the same slow time and
   the collective alone names nothing. Pairwise measurements do carry location, but
   each rank pair crosses several links (NIC, leaf, spine), and a slow pair is
   consistent with any of them. The analysis has to intersect the paths of the slow
   pairs over the topology and name the smallest component that explains them, and
   it has to prefer "this switch" over "these eight links" when every port of a
   switch is implicated.

## Design

### Backends

No GPU or InfiniBand on the build machine, so the runner, fault model and analysis
are built against a backend interface with three implementations:

- `simulated`: a topology-aware model of all-reduce, all-to-all and point-to-point
  bandwidth with injectable link faults and a seeded noise model. This is where the
  method is developed and where the detection and localisation rates are measured.
- `gloo`: real `torch.distributed` collectives over TCP between processes on one
  machine. Real timings, small numbers, no fabric to localise over. It proves the
  runner and the record format on real collectives.
- `nccl`: the same interface against the real backend. Written, not tested here, and
  marked so in the README and in the code.

### Topology

Nodes, GPUs, NICs, switches and links in YAML. Each link has a class (`nvlink`,
`nic-leaf`, `leaf-spine`), a nominal bandwidth, a latency, an admin state, and a
negotiated speed. Presets:

- `fat-tree`: two-tier non-blocking leaf-spine (Clos), after Al-Fares, Loukissas and
  Vahdat, "A Scalable, Commodity Data Center Network Architecture", SIGCOMM 2008.
- `rail-optimised`: each GPU's NIC connects to its own leaf switch (rail), leaves
  connected through spines, after the NVIDIA DGX SuperPOD reference architecture
  (DGX H100: 8 GPUs, 8 NICs per node, 32 nodes per scalable unit) and the
  description of rail-optimised networks in Wang et al., "How to Build Low-cost
  Networks for Large Language Models (without Sacrificing Performance)?",
  arXiv:2307.12169, 2023.
- `rail-only`: rails with no spine, inter-rail traffic goes over NVLink inside the
  node, from the same paper.
- `small`: two nodes of four GPUs on one leaf, for tests.

Paths are shortest paths. Where several equal-cost paths exist, one is chosen by a
deterministic hash of the rank pair (ECMP).

### Simulated collectives

Point-to-point time for size S on a path is `latency + S / min link bandwidth`, where
a link's bandwidth is shared equally among the flows crossing it at that moment.
All-to-all issues all rank-pair flows at once and records each pair's time. Ring
all-reduce takes `2(n-1)` steps of `S/n` bytes, each step as slow as the slowest ring
edge, so one bad link slows every rank, which is the behaviour that makes all-reduce
good for detection and useless for localisation. The algorithm bandwidth and bus
bandwidth definitions follow `nccl-tests` (`busbw = algbw * 2(n-1)/n` for all-reduce).

Noise: each operation's time is multiplied by a log-normal factor with a per-class
sigma (default 3 %), and with a small probability (default 2 %) by a straggler factor
drawn from a heavier tail. Both are seeded.

### Faults

Each fault names a component and is applied to the simulated backend with a seed:

- `degraded`: a link's bandwidth multiplied by a factor. Invisible to the static
  check unless `negotiated_speed` is also lowered (`speed_downgrade`).
- `intermittent`: each operation crossing the link suffers a retransmit penalty with
  probability p; a bimodal, not shifted, distribution.
- `flapping`: the link is down for seeded intervals of simulated time. Traffic
  reroutes if another path exists, otherwise the operation waits out the outage.
- `oversubscribed`: a switch whose uplinks carry background load; every flow through
  it gets a reduced share. Implicates every port of the switch, so localisation
  should name the switch, not a link.
- `miscabled_rail`: a GPU's NIC is plugged into the wrong leaf. Same-rail peers that
  should be one hop away are now three hops away through the spine.

### Test schedule

A schedule is a list of operations: all-reduce at several sizes, all-to-all at one
size, point-to-point bandwidth between selected rank pairs (by default every
same-rail pair and a sample of cross-rail pairs), each repeated a few times. The
runner records one row per operation and rank pair: operation, size, repeat, rank
pair, time, algorithm bandwidth, bus bandwidth. The whole default schedule is a few
hundred operations, which on real hardware is seconds.

### Analysis

1. **Baseline per link class.** Rank pairs are grouped by the class of their
   bottleneck link. Within a run the class median and median absolute deviation give
   a robust baseline, on the assumption that most pairs are healthy. A stored
   baseline from an earlier healthy run can be given instead and is preferred when
   present.
2. **Outliers with a false-positive budget.** For each rank pair a one-sided
   Mann-Whitney U test asks whether its samples are slower than the rest of its class
   (leave-one-out). The p-values are corrected with Holm's step-down so that the
   probability of reporting any slow pair on a healthy fabric is at most the budget
   (default 1 %). The rank test is chosen over a z-score because the noise is not
   Gaussian (stragglers, bimodal intermittent faults) and the samples per pair are
   few.
3. **Localisation.** Every tested pair's path is a set of links and switches. For
   each component, `hits` is the number of flagged pairs crossing it and `coverage`
   the number of tested pairs crossing it. Components are ranked by hit ratio, then
   hits. Components with identical hit sets are reported as one group (a NIC and its
   leaf link cannot be told apart by traffic). When most ports of a switch are
   implicated, the switch is named instead of its ports. This is boolean network
   tomography (Duffield, "Network Tomography of Binary Network Performance
   Characteristics", IEEE Trans. Inf. Theory 2006), as used for data-centre link
   failure inference by Pingmesh (Guo et al., SIGCOMM 2015) and NetBouncer (Tan et
   al., NSDI 2019).
4. **Collective gate.** All-reduce bus bandwidth is compared with the stored baseline
   when one exists, otherwise with the value the topology's nominal link speeds
   predict, with a tolerance. This detects but does not localise.

### Report

`pass` or `fail`, the suspect component (or group) with its hit ratio and the flagged
pairs as evidence, the static check result, and the schedule summary, as JSON and as
a short text summary.

## Levels

1. **Works.** `fabricready check --topology rail-optimised --fault degraded:...`
   runs the schedule on the simulated backend, analyses it and prints a report.
   The `gloo` backend runs the same schedule between local processes. Tests show
   each fault type is detected and localised at a stated rate on the simulated
   backend, and that the healthy false-alarm rate stays inside the budget. CI runs
   them.
2. **Measured.** Detection and localisation rate for each fault type against the
   static check, over fault severities and test durations, in `results/` and the
   README, including where the method loses (mild degradation, short schedules).
3. **Hard part.** Adaptive scheduling: spend the remaining time budget on the pairs
   that would most reduce localisation ambiguity. Multi-fault localisation.
   Mis-cabling named as such from latency hop counts.
4. **Proven.** Run on real hardware with the `nccl` backend. Load test the analysis
   on a 1024-GPU topology. Write-up.

## Done means

Level 1 is done when a stranger can clone the repo, run one command, and see a report
that names an injected fault; when the simulated-backend tests state and meet a
detection and localisation rate for every fault type; when the healthy false-alarm
rate measured over many seeded runs is within the stated budget; when the `gloo`
backend runs the same runner between local processes in CI; and when the README
follows `STANDARDS.md` with real output.

## Decisions

- 2026-12-25: Package is `fabricready`, CLI `fabricready`. The repo name is fixed by
  the roadmap; new module names avoid "harness".
- 2026-12-25: Rank test with Holm correction instead of z-scores, because the noise
  model is non-Gaussian and the per-pair sample count is small.
- 2026-12-25: `torch` is an optional dependency group (`gloo`), installed from the
  PyTorch CPU index so CI does not download CUDA wheels. The core package has no
  heavy dependencies.
- 2026-12-25: The within-run robust baseline is the default because the question is
  about a fabric with no history; a stored baseline is supported because real
  fabrics have one.
