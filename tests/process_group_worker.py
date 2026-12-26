"""One process of the multi-process test: `fabricready check` with the device calls replaced."""

import faulthandler
import os
import socket
import sys
import time
from dataclasses import replace
from datetime import timedelta
from functools import partial
from typing import Any

import torch
import torch.distributed as dist

from fabricready import cli, nccl
from fabricready.schedule import Pair, PairSize, Schedule, screening_schedule
from fabricready.topology import Topology


class HostTimer(nccl.NcclTimer):
    def _start_group(self, timeout_s: float) -> torch.device:
        dist.init_process_group("gloo", timeout=timedelta(seconds=timeout_s))
        return torch.device("cpu")

    def _sync(self) -> None:
        pass

    def exchange(self, pairs: tuple[Pair, ...], size_bytes: int, train: int) -> dict[Pair, float]:
        self.exchanges = getattr(self, "exchanges", 0) + 1
        if self.exchanges == int(os.environ.get("TEST_DIE_AT", 0)):
            time.sleep(4)  # longer than the others wait before they say that they are stuck
            os._exit(9)
        return super().exchange(pairs, size_bytes, train)

    def environment(self) -> dict[str, Any]:
        return {"torch": torch.__version__}


def short_schedule(topo: Topology, repeats: int, seed: int) -> Schedule:
    return replace(
        screening_schedule(topo, repeats, seed),
        pair_sizes=(PairSize(4096, 4), PairSize(1 << 20, 1)),
        allreduce_sizes=(1 << 20,),
        alltoall_sizes=(1 << 20,),
        collective_repeats=2,
    )


if __name__ == "__main__":
    faulthandler.dump_traceback_later(80)  # shows where a stuck process is
    socket.gethostname = lambda: os.environ["TEST_HOST"]
    nccl.NcclTimer = partial(HostTimer, timeout_s=40, stall_s=1.5)
    cli.screening_schedule = short_schedule
    cli.main(sys.argv[1:])
