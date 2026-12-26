# Finding the bad link before the job starts

## The question

Before a training job starts, can a test of a few seconds tell whether the GPU network
fabric is healthy, and if not, which link or switch is at fault?

A job on a fabric with one bad link runs at the speed of that link, for hours, before
anyone notices. The usual check is the inventory: is every port active and at its expected
rate? That misses a link that is up, at full rate, and slow. The other usual check is an
all-reduce sweep. It shows that something is slow, but every rank waits for the slowest
one, so all of them report the same time.

## The design

**Pairs, in rounds.** `torchrun` starts one process per GPU. Pairs of GPUs exchange data in
both directions at once. A round holds pairs that share neither a GPU nor the uplinks of a
leaf switch. Two pairs hashed onto one uplink would each see half the bandwidth and look
like a fault on a healthy fabric. The list of rounds is repeated as a whole, so a burst of
noise costs each pair one sample.

**PXN off.** `NCCL_PXN_DISABLE=1` is set for the test. With PXN on, NCCL carries cross-rail
traffic over NVLink to the GPU that owns the destination rail, and the spine is not tested.

**Classes.** A pair is compared with pairs of its own kind: inside a node, through one leaf,
or through a spine. The healthy time of a class and the spread between healthy pairs are
both estimated from the faster half of the class. In a fabric with four leaves, one bad leaf
slows half of the leaf-crossing pairs and would drag the median with it. The spread is split
into what lasts and what more samples remove, so that a pair with ten samples is not held to
the standard of a pair with four hundred.

**Three tests, one budget.**

- *Pairs.* Is a pair slower than the spread of healthy pairs explains, and by at least 5 %?
  Student's t on the logarithm of the pair's median time.
- *Components.* The same question for the mean over all pairs that surely cross a component,
  by at least 3 %. The harmless differences between pairs average out, so smaller faults show.
- *Tails.* Lost packets and flapping links leave the median alone. Samples far above their own
  pair's median are pooled over the pairs that cross a component, and compared with the rest
  by Fisher's exact test.

Holm's correction covers each family. The target is a 1 % chance that a healthy fabric fails.

**Likelihood.** For each component, how likely are the observed slowdowns if that component
were at fault? An endpoint does not know which spine its traffic takes, so a component counts
by the share of equal-cost paths that cross it. A fault slows all of one kind of traffic
through a component or, rarely, none of it, which tells a slow NIC from its GPU, whose NVLink
traffic is fine. Lasting slowdowns and stalls are scored separately and the better
explanation names the suspect. Components that fit equally well are reported together. This
is Boolean network tomography (Duffield, IEEE Trans. Inf. Theory 2006), used in data centres
by 007 (Arzani et al., NSDI 2018) and NetBouncer (Tan et al., NSDI 2019).

**Follow-up.** The first pass is short: about seven partners per GPU and ten repeats. What
comes next depends on what it saw.

- *Nothing significant yet.* Half of the next rounds go to the components that would best
  explain what little is odd. For each, the pairs are ranked by mutual information: how much
  one look at the pair tells the candidates, and a healthy fabric, apart. The other half goes
  to pairs from the whole fabric, which also fill the free places of every round, since a
  fault may not have shown yet.
- *Some pairs are very slow.* They run again one at a time. A NIC on the wrong leaf slows
  innocent pairs that share a round with it, and this clears them.
- *Several suspects are left.* Pairs that some of them cross and others do not, for as long as
  such pairs exist. Then the run ends.

Pairs that have not been measured come first. Measuring the same pair again mostly confirms
what is peculiar to that pair.

Looking at the data several times would spend the error budget several times. A quarter of it
is shared by the looks along the way, 6/(πk)² of that quarter for look k, and the last look
gets the rest. A strong fault passes any threshold early, and a weak one needs all of the
data. Every look tests every component, so choosing what to measure by what was seen does not
favour anyone.

**A thousand GPUs.** All pairs that join the same two leaves share what lies between them, so
the path search runs once per pair of leaves. Components are merged at that level before
they are spread over pairs, which matters when a leaf has a hundred uplinks that nothing can
tell apart.

## What was rejected

- **A rank test on samples.** The first version was a Mann-Whitney test per pair. Healthy
  pairs differ by a percent or two, and with enough samples every difference is
  significant. With generated healthy pairs 2 to 4 % apart it failed 15 to 22 % of healthy
  runs. The test on pairs that replaced it failed 8 of 750.
- **The class median as reference.** With half of one leaf's uplinks taken, the right leaf
  came first in 67 % of 30 runs. With the faster half as reference it was 100 %.
- **One spread for all pairs.** With follow-up, some pairs have ten samples and others
  hundreds. The first version failed 52 of 2,000 healthy runs of 4 s, all of the ones looked
  into because of a pair with ten samples. With an error for each pair it is 14.
- **An equal share of the budget for each look.** It starved the last look. With shares of
  6/(πk)² over all looks, a NIC link down 20 % of the time was found in 24 of 40 runs of
  2 s. With most of the budget kept for the end, and the last batch cut to fit the time left,
  it was 31 of 40 on the same seeds.
- **Testing only the suspects in follow-up**, on pairs that had no part in choosing them. That
  is also unbiased, but it throws the first pass away and never recovers from a wrong lead.
- **Ranking components by their share of slow pairs.** A bad uplink slows only the pairs
  routed over it, and this score cannot weigh that against a switch that all of them cross.
- **Letting the analysis know the routes of the timing model.** An early draft shared one
  hash function between the two, which would have measured nothing.

## Results

The timings come from `tests/fabric_model.py`. Its noise, latencies and stall times are
assumptions, listed at the top of the file. Four nodes of four GPUs, rail-optimised, 200 runs
per fault and 2,000 for a healthy fabric. Times are means, in seconds of the model's clock,
for the pair tests alone. "First" means that the faulty component is in the first suspect
group. All rows are in `results/generated-timings.csv`, written by `tests/sweep.py`.

### Against the static check, and fixed against follow-up

*Fixed* is `--fixed` with 40 repeats. *Follow-up* has a limit of 2 s.

| Fault | Static check | Fixed: found | first | time | Follow-up: found | first | time |
|---|---|---|---|---|---|---|---|
| NIC link at 50 %, port reports it | 100 % | 100 % | 100 % | 2.08 s | 100 % | 98.5 % | 0.59 s |
| NIC link at 50 % | 0 % | 100 % | 100 % | 2.08 s | 100 % | 98.5 % | 0.59 s |
| NIC link at 90 % | 0 % | 100 % | 99.5 % | 1.73 s | 100 % | 98.5 % | 0.34 s |
| NIC link at 93 % | 0 % | 100 % | 99.5 % | 1.72 s | 100 % | 98.5 % | 0.42 s |
| NIC link at 95 % | 0 % | 100 % | 99.5 % | 1.71 s | 100 % | 99.5 % | 0.66 s |
| NIC link at 97 % | 0 % | 38.5 % | 38.5 % | 1.71 s | 70 % | 70 % | 1.65 s |
| One uplink at 50 % | 0 % | 100 % | 99.5 % | 2.11 s | 100 % | 99 % | 0.61 s |
| One uplink at 90 % | 0 % | 100 % | 99.5 % | 1.74 s | 100 % | 97.5 % | 0.40 s |
| NIC link, 20 % chance of a retransmit per 64 MiB | 0 % | 100 % | 100 % | 1.76 s | 100 % | 94.5 % | 0.50 s |
| NIC link, 10 % chance | 0 % | 99.5 % | 96 % | 1.73 s | 100 % | 95.5 % | 1.00 s |
| NIC link, 5 % chance | 0 % | 44.5 % | 42 % | 1.72 s | 72.5 % | 70.5 % | 1.85 s |
| NIC link, 2 % chance | 0 % | 1 % | 1 % | 1.71 s | 5 % | 4 % | 1.99 s |
| NIC link down 20 % of the time | 22.5 % | 89.5 % | 85.5 % | 2.08 s | 86 % | 83.5 % | 1.73 s |
| NIC link down 5 % of the time | 3 % | 59.5 % | 57 % | 1.77 s | 60 % | 59 % | 1.85 s |
| 50 % of a leaf's uplinks taken | 0 % | 100 % | 100 % | 2.62 s | 100 % | 100 % | 0.94 s |
| 10 % of a leaf's uplinks taken | 0 % | 100 % | 100 % | 1.79 s | 100 % | 99.5 % | 0.34 s |
| NIC cabled to the wrong leaf | 0 % | 100 % | 100 % | 1.77 s | 100 % | 98.5 % | 0.50 s |

With about twice the time, fixed with 80 repeats and follow-up with a limit of 4 s, for the
faults that are hard to see:

| Fault | Fixed: found | first | time | Follow-up: found | first | time |
|---|---|---|---|---|---|---|
| NIC link at 97 % | 44 % | 43.5 % | 3.37 s | 75 % | 74.5 % | 2.79 s |
| NIC link, 20 % chance of a retransmit per 64 MiB | 100 % | 100 % | 3.47 s | 100 % | 94.5 % | 0.50 s |
| NIC link, 10 % chance | 100 % | 100 % | 3.42 s | 100 % | 95.5 % | 1.02 s |
| NIC link, 5 % chance | 88 % | 87 % | 3.39 s | 97.5 % | 96.5 % | 2.71 s |
| NIC link, 2 % chance | 3 % | 2.5 % | 3.37 s | 14.5 % | 11.5 % | 3.97 s |
| NIC link down 20 % of the time | 100 % | 97 % | 4.15 s | 100 % | 99.5 % | 2.26 s |
| NIC link down 5 % of the time | 95.5 % | 93.5 % | 3.50 s | 92 % | 90.5 % | 2.97 s |

### False alarms

| Schedule | False alarms in 2,000 healthy runs | Test time |
|---|---|---|
| fixed, 10 repeats | 3 (0.15 %) | 0.46 s |
| fixed, 40 repeats | 4 (0.2 %) | 1.70 s |
| fixed, 80 repeats | 5 (0.25 %) | 3.36 s |
| follow-up, limit 1 s | 9 (0.45 %) | 0.99 s |
| follow-up, limit 2 s | 12 (0.6 %) | 1.99 s |
| follow-up, limit 4 s | 14 (0.7 %) | 3.99 s |

### What the component test adds

Fixed schedule, 40 repeats, share of runs in which the fault was found:

| Fault | Pairs and tails only | With the component test |
|---|---|---|
| NIC link at 50 % | 100 % | 100 % |
| NIC link at 90 % | 100 % | 100 % |
| NIC link at 93 % | 97.5 % | 100 % |
| NIC link at 95 % | 65 % | 100 % |
| NIC link at 97 % | 11 % | 38.5 % |

### Up to 1,024 GPUs

Nodes of 8 GPUs, rail-optimised, one run per row, with 5 s of modelled time after the first
pass. Planning, decisions and analysis are measured on a GitHub Actions runner (AMD EPYC
7763, 4 threads, Python 3.13). The first pass is in seconds of the timing model. The fault is
one NIC link. All columns are in `results/analysis-load.csv`, written by `tests/load.py`.

| Ranks | Fault | Plan the first pass | First pass, modelled | First decision | Slowest decision | Samples | Final analysis | Named |
|---|---|---|---|---|---|---|---|---|
| 64 | none | 0.01 s | 0.69 s | 0.06 s | 0.38 s | 123,980 | 0.76 s | pass |
| 64 | NIC at 50 % | 0.01 s | 0.77 s | 0.03 s | 0.03 s | 4,720 | 0.03 s | the NIC |
| 64 | NIC at 95 % | 0.01 s | 0.69 s | 0.03 s | 0.03 s | 4,600 | 0.02 s | the NIC |
| 128 | none | 0.02 s | 1.2 s | 0.12 s | 0.62 s | 178,420 | 1.1 s | pass |
| 128 | NIC at 50 % | 0.02 s | 1.3 s | 0.06 s | 0.06 s | 9,180 | 0.06 s | the NIC |
| 128 | NIC at 95 % | 0.02 s | 1.2 s | 0.06 s | 0.06 s | 9,080 | 0.05 s | the NIC |
| 256 | none | 0.04 s | 2.3 s | 0.21 s | 0.51 s | 152,640 | 0.77 s | pass |
| 256 | NIC at 50 % | 0.04 s | 2.4 s | 0.13 s | 0.13 s | 18,360 | 0.12 s | the NIC |
| 256 | NIC at 95 % | 0.04 s | 2.3 s | 0.13 s | 0.13 s | 18,260 | 0.10 s | the NIC |
| 512 | none | 0.10 s | 4.5 s | 0.48 s | 0.66 s | 160,740 | 0.82 s | pass |
| 512 | NIC at 50 % | 0.10 s | 4.6 s | 0.28 s | 0.29 s | 36,720 | 0.25 s | the NIC |
| 512 | NIC at 95 % | 0.10 s | 4.5 s | 0.28 s | 0.28 s | 36,620 | 0.20 s | the NIC |
| 1,024 | none | 0.31 s | 9.0 s | 1.2 s | 1.7 s | 183,360 | 1.6 s | pass |
| 1,024 | NIC at 50 % | 0.31 s | 9.1 s | 0.62 s | 0.68 s | 73,320 | 0.59 s | the NIC |
| 1,024 | NIC at 95 % | 0.32 s | 9.0 s | 0.61 s | 0.61 s | 73,220 | 0.45 s | the NIC |
