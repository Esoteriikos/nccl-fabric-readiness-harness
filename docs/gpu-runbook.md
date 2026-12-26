# GPU runbook

What to run on GPUs, in order. Times are estimates for planning. Steps 2 to 5 fit in one
two-hour allocation.

| Step | Hardware | Time | Writes |
|---|---|---|---|
| 1. One host | 2 or more NVIDIA GPUs in one host | 5 min | `node.json` |
| 2. Healthy fabric | 4 nodes of 8 GPUs with one NIC per GPU, RoCE or InfiniBand | 20 min | `results/cluster/healthy/` |
| 3. One NIC limited | the same, RoCE NICs, root on one node | 15 min | `results/cluster/nic-half/` |
| 4. Uplinks loaded | the same, and 2 spare hosts on different leaves | 15 min | `results/cluster/uplinks/` |
| 5. Test length | the same as for step 3 | 40 min | `results/cluster/nic-95-*/` |
| 6. Large job | 128 nodes of 8 GPUs | 20 min | `results/cluster/healthy-1024/` |
| 7. In service | a cluster with a job prologue | weeks | one report per job |

Each folder holds the static check of every node, the `all_reduce_perf` output, and for every
run of this tool the samples, the report and its log. `scripts/cluster_table.py` turns the
folders into the README table.

## Before the first step

On every node, or once on a shared file system:

```bash
git clone https://github.com/Esoteriikos/nccl-fabric-readiness-harness
cd nccl-fabric-readiness-harness
pip install '.[nccl]'

git clone https://github.com/NVIDIA/nccl-tests
make -C nccl-tests MPI=1 MPI_HOME=<mpi> NCCL_HOME=<nccl>
export ALL_REDUCE_PERF=$PWD/nccl-tests/build/all_reduce_perf
```

Describe the fabric in `fabric.yaml`, as in the README quickstart. Three things decide
whether the result means anything:

- `hosts` maps each node to its hostname.
- `nic_devices` names the NIC that NCCL uses for each GPU. `nvidia-smi topo -m` shows the
  closest one, and `NCCL_DEBUG=INFO` prints the one NCCL picked.
- Each NIC hangs off the leaf it is really cabled to, except when cabling is what you test.

## 1. One host

```bash
pip install pytest
pytest -m gpu
```

Then look at a report by hand, with G the number of GPUs in the host:

```bash
fabricready topology small --nodes 1 --gpus-per-node G -o node.yaml
torchrun --standalone --nproc-per-node=G -m fabricready check -t node.yaml --json node.json
```

Good: the test passes, `node.json` has the GPU name and NCCL version, and intra-node
bandwidth is near what `nvidia-smi nvlink --status` adds up to.

## 2. Healthy fabric

```bash
salloc --nodes=4 --gpus-per-node=8 --exclusive
scripts/cluster-row.sh healthy fabric.yaml
```

Good: five passes. A failure here is a real fault or a wrong `fabric.yaml`. Read the
report before going on, since every later step is compared with this one. Keep
`results/cluster/healthy/run-1.json` as the baseline for this fabric.

## 3. One NIC limited to half rate

For a NIC of 400 Gbit/s on the node that `fabric.yaml` calls `n1`:

```bash
scripts/inject.sh nic-limit <host of n1> <interface> 200
scripts/cluster-row.sh nic-half fabric.yaml
scripts/inject.sh nic-clear <host of n1> <interface>
```

`mlnx_qos` limits what the NIC sends, and applies to RoCE.

## 4. One leaf's uplinks carrying other traffic

Pick two hosts outside the allocation, one on the leaf to load and one on another leaf:

```bash
scripts/inject.sh uplink-load <device> <receiver> <sender> 900
scripts/cluster-row.sh uplinks fabric.yaml
```

One pair of hosts loads one NIC's worth of the leaf's uplinks. Use several pairs to take a
larger share, and note how many in the row.

## Print the rows

`=` names the component that was broken:

```bash
python scripts/cluster_table.py results/cluster/healthy \
  results/cluster/nic-half=n1-nic2 results/cluster/uplinks=leaf0:uplinks
```

Then clean up and run step 2 once more as `healthy-after`, to show that the fault is gone.

## 5. Test length

With the NIC limited to 380 Gbit/s, which takes the most samples to see:

```bash
scripts/inject.sh nic-limit <host of n1> <interface> 380
for s in 2 5 20; do
  MAX_SECONDS=$s scripts/cluster-row.sh nic-95-${s}s fabric.yaml
done
for n in 10 40 80; do
  OPTIONS="--fixed --repeats $n" scripts/cluster-row.sh nic-95-fixed-$n fabric.yaml
done
scripts/inject.sh nic-clear <host of n1> <interface>
```

`duration_s` in the reports, and how many of the runs found the NIC, show what follow-up
saves over a schedule decided beforehand. They also show what connection setup costs: NCCL
connects two ranks on their first exchange, and follow-up picks pairs that have not met.

## 6. Large job

```bash
salloc --nodes=128 --gpus-per-node=8 --exclusive
MAX_SECONDS=60 RUNS=2 scripts/cluster-row.sh healthy-1024 fabric-1024.yaml
```

Compare `duration_s` in the report with the modelled first pass in
`results/analysis-load.csv`, and watch the memory of the first process.

## 7. Faults found in service

Run the check in the job prologue and keep every report:

```bash
torchrun ... -m fabricready check -t fabric.yaml --max-seconds 10 \
  --save /shared/fabricready/$SLURM_JOB_ID.json --json /shared/fabricready/$SLURM_JOB_ID-report.json
```

For each failure, write down what the repair found: the component, the cause, and whether
the first suspect was right. For each job that was slow after a pass, write down why. The
result is the number of runs, and how many failures a repair confirmed.
