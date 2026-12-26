"""One process of the multi-process runner test: NcclTimer with the device calls replaced."""

import os
import socket
import sys
from dataclasses import replace
from datetime import timedelta

import torch
import torch.distributed as dist

from fabricready import presets
from fabricready.nccl import NcclTimer
from fabricready.records import Run
from fabricready.runner import run
from fabricready.schedule import PairSize, default_schedule


class HostTimer(NcclTimer):
    def _start_group(self, timeout_s: float) -> torch.device:
        dist.init_process_group("gloo", timeout=timedelta(seconds=timeout_s))
        return torch.device("cpu")

    def _sync(self) -> None:
        pass


def main() -> None:
    socket.gethostname = lambda: os.environ["TEST_HOST"]
    topo = presets.small(nodes=2, gpus_per_node=2)
    schedule = replace(
        default_schedule(topo, repeats=3),
        pair_sizes=(PairSize(4096, 4), PairSize(1 << 20, 1)),
        allreduce_sizes=(1 << 20,),
        alltoall_sizes=(1 << 20,),
        collective_repeats=2,
    )
    timer = HostTimer(topo, timeout_s=30)
    timer.reserve(schedule)
    records = run(schedule, timer)
    if timer.process == 0:
        Run(topo.to_dict(), records, schedule.describe()).save(sys.argv[1])
    timer.close()


if __name__ == "__main__":
    main()
