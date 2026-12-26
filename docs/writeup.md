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
slows half of the leaf-crossing pairs and would drag the median with it.

**Shift test.** Is a pair slower than the spread of healthy pairs explains, and by at least
5 %? Student's t on the logarithm of the pair's median time.

**Tail test.** Lost packets and flapping links leave the median alone. Samples far above
their own pair's median are pooled over all pairs that cross a component, and compared with
the rest by Fisher's exact test.

**Budget.** Holm's correction covers both families. The target is a 1 % chance that a healthy
fabric fails.

**Likelihood.** For each component, how likely are the observed slow and normal pairs if
that component were at fault? An endpoint does not know which spine its traffic takes, so
a component counts by the share of equal-cost paths that cross it. Components that fit
equally well are reported together. This is Boolean network tomography (Duffield, IEEE
Trans. Inf. Theory 2006), used in data centres by 007 (Arzani et al., NSDI 2018) and
NetBouncer (Tan et al., NSDI 2019).

## What was rejected

- **A rank test on samples.** The first version was a Mann-Whitney test per pair. Healthy
  pairs differ by a percent or two, and with enough samples every difference is
  significant. With generated healthy pairs 2 to 4 % apart it failed 15 to 22 % of healthy
  runs. The current test failed 8 of 750.
- **The class median as reference.** With half of one leaf's uplinks taken, the right leaf
  came first in 67 % of 30 runs. With the faster half as reference it was 100 %.
- **Ranking components by their share of slow pairs.** A bad uplink slows only the pairs
  routed over it, and this score cannot weigh that against a switch that all of them cross.
- **Letting the analysis know the routes of the timing model.** An early draft shared one
  hash function between the two, which would have measured nothing.

## Results so far

No number here comes from a GPU cluster yet. The NCCL code has been run end to end
only with its CUDA calls and process group replaced, across four local processes. The rows
for real hardware in the README are open.

The rates below come from `tests/fabric_model.py`. Its noise, latencies and stall times are
assumptions, listed at the top of the file, and real fabrics will differ. Four nodes of four
GPUs, rail-optimised, 40 runs per row, 400 for healthy. All rows are in
`results/generated-timings.csv`, written by `tests/sweep.py`.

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

## Where it loses

- **Small slowdowns.** Near and below the 5 % tolerance the rates fall quickly: 80 % at 95 %
  of link speed, 3 % at 97 %. The rank test was stronger here, at the price of the budget.
- **Rare events in a short test.** A 5 % chance of a retransmit per 64 MiB is found in 48 % of
  default runs and 5 % of short ones.
- **Faults that the port reports.** The static check finds these just as well and costs
  nothing. An audit with `ibnetdiscover` or LLDP finds wrong cabling with more certainty.
- **One uplink among several.** Spines are interchangeable from the endpoints' view, so the
  report names all uplinks of the leaf, not the cable.
- **NIC, PCIe link and cable.** The same pairs cross them, so they are reported together.
- **One fault at a time.** With two faults the report names the one that explains more.
- **Direction.** Pairs send both ways at once, so the slow direction is not named.
- **A dead link** stops NCCL. The waiting process says which exchange it is stuck in, and the
  job ends on the NCCL timeout without a report.
- **A fabric that is slow everywhere** looks uniform. It takes a saved healthy run
  (`--baseline`), or a drop below 60 % of the rated speed.
- **Noise shared by a whole node**, such as a busy CPU, is reported as a fault of that node.
