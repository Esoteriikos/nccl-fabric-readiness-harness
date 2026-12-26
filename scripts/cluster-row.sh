#!/usr/bin/env bash
# Measures one row of the cluster table: static check, nccl-tests, and this tool.
#
#   scripts/cluster-row.sh <row> <fabric.yaml>
#
# Run it from the repository root, inside a Slurm allocation that holds exactly the nodes of
# fabric.yaml, on a file system that all of them share. Inject the fault first, with
# scripts/inject.sh. Results go to results/cluster/<row>/.
#
#   RUNS=5                       how often to run this tool
#   MAX_SECONDS=10               its time limit for pair tests
#   OPTIONS="--fixed"            more options for `fabricready check`
#   ALL_REDUCE_PERF=<path>       default: all_reduce_perf from PATH, built with MPI=1
#   MPI=pmix                     what srun --mpi takes on this cluster
set -euo pipefail

row=$1
topology=$2
runs=${RUNS:-5}
out=results/cluster/$row
: "${SLURM_JOB_ID:?run this inside a Slurm allocation}"

read -r nodes gpus < <(python - "$topology" <<'PY'
import sys
from fabricready.cli import load_topology
topo = load_topology(sys.argv[1])
print(len(topo.nodes), topo.world_size // len(topo.nodes))
PY
)
head_node=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
mkdir -p "$out"
cp "$topology" "$out/fabric.yaml"
{
  echo "commit $(git rev-parse --short HEAD)"
  echo "date $(date -u +%Y-%m-%dT%H:%MZ)"
  echo "nodes $nodes"
  echo "gpus_per_node $gpus"
  echo "gpu $(srun --nodes=1 --ntasks=1 nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
} > "$out/about.txt"

echo "static check"
srun --nodes="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=0 \
  python -m fabricready static --topology "$topology" > "$out/static.txt" 2>&1 || true

echo "nccl-tests"
srun --nodes="$nodes" --ntasks-per-node="$gpus" --mpi="${MPI:-pmix}" \
  "${ALL_REDUCE_PERF:-all_reduce_perf}" -b 1M -e 512M -f 8 -g 1 > "$out/nccl-tests.txt"

for i in $(seq "$runs"); do
  echo "fabricready, run $i of $runs"
  # A fabric that fails makes torchrun fail. A test that could not run leaves no report.
  srun --nodes="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=0 \
    torchrun --nnodes="$nodes" --nproc-per-node="$gpus" \
    --rdzv-backend=c10d --rdzv-endpoint="$head_node:29500" --rdzv-id="$SLURM_JOB_ID-$row-$i" \
    -m fabricready check --topology "$topology" --max-seconds "${MAX_SECONDS:-10}" --seed "$i" \
    ${OPTIONS:-} \
    --save "$out/run-$i.json" --json "$out/report-$i.json" > "$out/check-$i.txt" 2>&1 || true
  if [[ ! -f $out/report-$i.json ]]; then
    echo "run $i did not finish, see $out/check-$i.txt" >&2
    exit 1
  fi
done
echo "done: $out"
