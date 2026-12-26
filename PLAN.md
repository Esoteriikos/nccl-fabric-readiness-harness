# Plan: nccl-fabric-readiness-harness

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** NCCL and RoCE test runner, InfiniBand fault model, link regressions caught against static checks

**Resume names:** Fabric Readiness Harness, Fabric Replay Bench

## Status

Level 1: the code is complete, and the NCCL path has not been executed on GPUs yet.
Level 2 is half done: the rates below are from generated timings, and the comparison on a
GPU cluster is open.

What has been checked, on a machine without GPUs:

- `check` runs end to end across four processes with the CUDA calls and the process
  group replaced (`tests/test_process_group.py`).
- The analysis finds and names injected faults in generated timings at the rates asserted
  in `tests/test_analysis.py`.

What only a GPU cluster can check: NCCL timings and their noise, whether 40 repeats are
enough on real links, and every row of the results table in the README.

### Rates on generated timings

Source: `tests/fabric_model.py`, whose noise and latency constants are assumptions.
Four nodes of four GPUs, rail-optimised, 40 trials per row, 400 for healthy. All rows are
in `results/generated-timings.csv`, written by
`uv run python tests/sweep.py results/generated-timings.csv`.

"First" means that the faulty component is in the first suspect group. The short test has
10 repeats and takes 0.5 to 0.7 s of modelled time, the default has 40 and takes about 2 s.

| Fault | Static check | Short: found | first | Default: found | first |
|---|---|---|---|---|---|
| None (false alarms) | 0 % | 0.7 % | | 0 % | |
| NIC link at 50 %, port reports it | 100 % | 100 % | 100 % | 100 % | 100 % |
| NIC link at 50 % | 0 % | 100 % | 100 % | 100 % | 100 % |
| NIC link at 93 % | 0 % | 85 % | 83 % | 100 % | 98 % |
| NIC link at 95 % | 0 % | 38 % | 20 % | 80 % | 68 % |
| NIC link at 97 % | 0 % | 8 % | 3 % | 3 % | 3 % |
| One uplink at 50 % | 0 % | 100 % | 95 % | 100 % | 95 % |
| NIC link, 10 % chance of a retransmit per 64 MiB | 0 % | 18 % | 18 % | 100 % | 95 % |
| NIC link, 5 % chance | 0 % | 5 % | 5 % | 48 % | 45 % |
| NIC link down 20 % of the time | 10 to 18 % | 20 % | 18 % | 98 % | 93 % |
| NIC link down 5 % of the time | 3 to 10 % | 8 % | 8 % | 73 % | 65 % |
| 10 % of a leaf's uplinks taken | 0 % | 100 % | 73 % | 100 % | 100 % |
| NIC cabled to the wrong leaf | 0 % | 93 % | 75 % | 100 % | 95 % |

The method loses on slowdowns near and below its 5 % tolerance, and on rare events when
the test is short. The static check is as good, and free, when the port itself reports the
problem. A static check that also audits cabling would find the wrong leaf every time.

## The question

Before a training job starts, can a test that runs for a few seconds tell whether the
GPU network fabric is healthy, and if it is not, which link or switch is at fault?

A job that starts on a fabric with one bad link runs at the speed of that link for
hours before anyone notices. The usual answer is to look at the inventory (is every
link up, did it negotiate the expected speed) and then start the job. That misses
links that are up at full speed and still slow.

## The baseline

Static inventory checks: every port is active, every port negotiated the expected
rate. `ibstat`, `ibdiagnet` and `ethtool` report these; here they are read from
`/sys/class/infiniband`. They cannot see a link that is up at full rate and dropping
packets, a link that flaps between probes, or a switch whose uplinks are saturated.

The second baseline is an `nccl-tests` all-reduce sweep. It detects a slow fabric, but
every rank waits for the slowest one, so it cannot say which link is at fault.

## The hard problem

1. **Telling a degraded link from normal variance in a few seconds.** Each rank pair
   gets only a handful of samples, the noise has a heavy tail, and hundreds of pairs
   are tested at once. The detector needs a stated false-positive budget that holds
   over the whole run, not per pair.

2. **Localising the fault in a multi-tier fabric.** Every rank pair crosses several
   links, so one slow pair is consistent with any of them. Between leaves, ECMP or the
   subnet manager picks the spine, and an endpoint does not know which. The analysis
   has to find the component that best explains which pairs are slow and which are
   not, and has to say so when several components explain it equally well.

## Design

### Runner

`torchrun` starts one process per GPU. Each process joins one NCCL process group and
walks the same schedule. Collectives are timed on every rank and the slowest rank
counts. Pair tests are grouped into rounds:

- A pair test is a simultaneous exchange (`batch_isend_irecv`), so it loads both
  directions of every link on the path.
- A GPU is in at most one pair per round, so a round tests many NICs at once.
- A leaf switch carries at most one leaf-crossing pair per round. Otherwise two pairs
  could hash onto one uplink, and a healthy fabric would show pairs at half speed.
- Repeats are interleaved: the whole list of rounds runs once, then again. A burst of
  noise then touches every pair once instead of every sample of one pair, and a
  flapping link gets sampled across the full run.
- Small messages are sent as a train of exchanges inside one timed sample, because
  the timer and barrier jitter is as large as one small exchange.

`NCCL_PXN_DISABLE=1` is set for the run. With PXN on, NCCL sends cross-rail traffic
over NVLink to the GPU that owns the destination rail, and the spine is never tested.

### Analysis

1. **Classes.** Pairs are compared only with pairs of the same kind: inside a node,
   through one leaf, through a spine. Each time is divided by the healthy time of its
   class. That time, and how much healthy pairs differ, are estimated from the faster
   half of the class, because one bad leaf of four slows half of all leaf-crossing pairs.
2. **Shift test.** Is a pair's median slower than the spread of healthy pairs explains?
   Student's t on the logarithm, with one degree of freedom per five pairs because the
   spread is estimated from few of them. A flagged pair must also be 5 % slower.
3. **Tail test.** Intermittent errors and flaps leave the median alone and add a few
   very slow samples, too few per pair to notice. Samples far above their own pair's
   median are counted per component, pooling every pair that crosses it, against the rate
   elsewhere (Fisher's exact test).
4. **Budget.** Holm's correction over each family, half the budget to each.
5. **Localisation.** For each component, the likelihood of the observed slow and
   normal pairs if that component were the faulty one, with each pair weighted by the
   chance its traffic crosses the component over all equal-cost paths. Components
   that fit equally well are reported together. This is Boolean network tomography
   (Duffield, IEEE Trans. Inf. Theory 2006) as used in data centres by NetBouncer
   (Tan et al., NSDI 2019) and 007 (Arzani et al., NSDI 2018).
6. **Whole-class check.** If every pair of a class is slow, comparing them with each
   other shows nothing. The class median is checked against a stored baseline, or
   against the nominal link rate when there is none.

### Report

Pass or fail, the suspect with its evidence, the static check result, and the
collective bandwidths, as text and JSON. The exit code is 0 only for a pass, so that a
job prologue can gate on it.

### Fault model

`tests/` holds a fabric timing model used to exercise the analysis with generated
timings: degraded link, intermittent retransmits, flapping link, saturated switch
uplinks, NIC cabled to the wrong leaf. It routes each flow by its own ECMP hash, which
the analysis never sees. It is a test fixture, not a backend.

## Levels

1. **Works.** `torchrun ... -m fabricready check --topology fabric.yaml` runs the
   schedule over NCCL and prints a report. `fabricready analyse` does the same from a
   recorded run. Tests on generated timings show each fault type is detected and
   localised at a stated rate and healthy false alarms stay inside the budget.
2. **Measured.** On a GPU cluster with injected faults: detection and localisation
   against static checks and an `nccl-tests` sweep. On generated timings: the same
   rates over severity and test length, including where the method loses.
3. **Hard part.** Spend the remaining time on the pairs that best separate the
   remaining suspects. Several faults at once. Use known routes when the subnet
   manager can supply them.
4. **Proven.** Runs on real faults in a real cluster, analysis load test at 1024
   GPUs, write-up.

## Decisions

- 2026-12-25: Package and command are named `fabricready`. The repo name is fixed by
  the roadmap.
- 2026-12-26: NCCL is the only backend. The fabric timing model moved to `tests/`.
- 2026-12-26: Route choice is unknown to the analysis. An earlier draft let the
  analysis use the same hash as the timing model, which would have measured nothing.
- 2026-12-26: The likelihood replaces ranking components by hit ratio. With unknown
  routes a bad uplink slows only some of the pairs that might cross it, and a hit
  ratio cannot weigh that against a switch that all of them cross.
- 2026-12-26: Pair tests are exchanges, so the faulty direction is not reported. One
  direction at a time would double the test length.
- 2026-12-26: The class reference moved from the median to the faster half of the class.
  On generated timings with four leaves and half of one leaf's uplinks taken, the right
  leaf came first in 67 % of 30 runs with the median and in 100 % after the change.
- 2026-12-26: The shift test compares pairs, not samples. The version before it was a
  Mann-Whitney test on samples, plus a tolerance that took the measured spread as exact.
  When the generated healthy pairs differed by 2 to 4 % it failed 15 to 22 % of healthy
  runs against a budget of 1 %. The current test failed 8 of 750. The cost is power near
  the tolerance: a link at 95 % speed was found in 19 of 30 runs, where the rank test with
  a fixed 5 % tolerance found it in all 30.
- 2026-12-26: Outliers are counted against the pair's own median. Counted against the
  class, a healthy pair that is always a little slow looked intermittent.
