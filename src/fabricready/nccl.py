"""Times collectives and pair exchanges over NCCL through torch.distributed.

One process per GPU, started by torchrun.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from fabricready import inventory
from fabricready.placement import match_processes
from fabricready.records import Record
from fabricready.schedule import Pair, Schedule
from fabricready.topology import Topology

# With PXN on, cross-rail traffic goes over NVLink to the GPU that owns the destination
# rail and never reaches the spine switches this test is meant to load.
RUN_ENV = {"NCCL_PXN_DISABLE": "1"}


class NcclTimer:
    """Implements runner.Timer. Pairs are topology ranks, not process ranks."""

    def __init__(self, topo: Topology, timeout_s: float = 120.0, stall_s: float = 15.0) -> None:
        for key, value in RUN_ENV.items():
            os.environ.setdefault(key, value)
        self._start = time.monotonic()
        self.topo = topo
        self.device = self._start_group(timeout_s)
        self.process = dist.get_rank()
        host = socket.gethostname()
        local_rank = int(os.environ["LOCAL_RANK"])
        self.process_of = match_processes(topo, self._all((host, local_rank)))
        self.rank = self.process_of.index(self.process)
        self.gpu = topo.gpus[topo.ranks[self.rank]]
        self._token = torch.zeros(1, device=self.device)
        self._send = torch.zeros(0, dtype=torch.uint8, device=self.device)
        self._recv = torch.zeros(0, dtype=torch.uint8, device=self.device)
        self._doing: tuple[str, float] | None = None
        threading.Thread(target=self._watch, args=(stall_s,), daemon=True).start()

    def _start_group(self, timeout_s: float) -> torch.device:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", timeout=timedelta(seconds=timeout_s), device_id=device)
        return device

    def _sync(self) -> None:
        torch.cuda.synchronize(self.device)

    # -- runner.Timer -------------------------------------------------------

    def allreduce(self, size_bytes: int) -> float:
        buf = self._buffers(size_bytes)[0][:size_bytes].view(torch.float32)
        return self._time(f"allreduce of {size_bytes} bytes", lambda: dist.all_reduce(buf))

    def alltoall(self, size_bytes: int) -> float:
        size = size_bytes - size_bytes % dist.get_world_size()
        send, recv = self._buffers(size)
        return self._time(
            f"alltoall of {size_bytes} bytes",
            lambda: dist.all_to_all_single(recv[:size], send[:size]),
        )

    def exchange(self, pairs: tuple[Pair, ...], size_bytes: int, train: int) -> dict[Pair, float]:
        mine = next((p for p in pairs if self.rank in p), None)
        if mine is None:
            self._time("waiting", lambda: None)
            return {}
        other = mine[1] if mine[0] == self.rank else mine[0]
        peer = self.process_of[other]
        send, recv = self._buffers(size_bytes)

        def body() -> None:
            for _ in range(train):
                works = dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, send[:size_bytes], peer),
                        dist.P2POp(dist.irecv, recv[:size_bytes], peer),
                    ]
                )
                for work in works:
                    work.wait()

        what = f"exchange of {size_bytes} bytes with {self.topo.ranks[other]}"
        return {mine: self._time(what, body) / train}

    def gather(self, records: list[Record]) -> list[list[Record]]:
        return self._all(records)

    def decide(self, make: Callable[[], Any]) -> Any:
        return self._all(make() if self.process == 0 else None)[0]

    def elapsed_s(self) -> float:
        return time.monotonic() - self._start

    # -- around the run -----------------------------------------------------

    def inventory(self) -> list[str]:
        """Static check of every node, on every process."""
        mine: list[str] = []
        if self.gpu.index == min(
            g.index for g in self.topo.gpus.values() if g.node == self.gpu.node
        ):
            mine = inventory.check_node(self.topo, self.gpu.node, inventory.read_ports())
        return [problem for problems in self._all(mine) for problem in problems]

    def reserve(self, schedule: Schedule) -> None:
        """Allocate buffers for the largest operation before anything is timed."""
        sizes = [*schedule.allreduce_sizes, *schedule.alltoall_sizes]
        self._buffers(max([*sizes, *(s.bytes for s in schedule.pair_sizes)]))

    def environment(self) -> dict[str, Any]:
        return {
            "torch": torch.__version__,
            "nccl": ".".join(map(str, torch.cuda.nccl.version())),
            "gpu": torch.cuda.get_device_name(self.device),
            "world_size": dist.get_world_size(),
            "env": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
        }

    def close(self) -> None:
        dist.destroy_process_group()

    # -- internals ----------------------------------------------------------

    def _all(self, value: Any) -> list[Any]:
        out: list[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(out, value)
        return out

    def _buffers(self, size_bytes: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._send.numel() < size_bytes:
            self._send = torch.zeros(size_bytes, dtype=torch.uint8, device=self.device)
            self._recv = torch.zeros(size_bytes, dtype=torch.uint8, device=self.device)
        return self._send, self._recv

    def _time(self, what: str, body: Callable[[], object]) -> float:
        """Microseconds from a common start until the GPU has finished `body`."""
        self._doing = (what, time.monotonic())
        dist.all_reduce(self._token)
        self._sync()
        start = time.perf_counter()
        body()
        self._sync()
        elapsed = time.perf_counter() - start
        self._doing = None
        return elapsed * 1e6

    def _watch(self, stall_s: float) -> None:
        """Say what this rank is stuck on, since NCCL itself only reports a timeout later."""
        reported: tuple[str, float] | None = None
        while True:
            time.sleep(1.0)
            doing = self._doing
            if doing and doing is not reported and time.monotonic() - doing[1] > stall_s:
                print(
                    f"fabricready: {self.gpu.name} stuck for {stall_s:g} s in {doing[0]}",
                    file=sys.stderr,
                    flush=True,
                )
                reported = doing
