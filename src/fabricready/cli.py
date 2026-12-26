"""Command line entry point.

Exit codes: 0 pass, 1 fail, 2 the test could not run. torchrun turns any failure into 1,
so behind it the report file tells a failed fabric (verdict "fail") from a failed test (no
file).
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

import click

from fabricready import __version__, inventory, presets, report
from fabricready.analysis import Settings
from fabricready.placement import PlacementError
from fabricready.records import Run
from fabricready.runner import run as run_schedule
from fabricready.schedule import default_schedule
from fabricready.topology import Topology


def load_topology(spec: str) -> Topology:
    """A preset name, optionally sized (`rail-optimised:4x8`), or a YAML path."""
    name, _, size = spec.partition(":")
    if name in presets.PRESETS:
        try:
            sizes = [int(n) for n in size.split("x")] if size else []
        except ValueError:
            raise click.BadParameter(f"{spec!r}: write the size as NODESxGPUS") from None
        if len(sizes) > 2:
            raise click.BadParameter(f"{spec!r}: write the size as NODESxGPUS")
        return presets.build(name, **dict(zip(("nodes", "gpus_per_node"), sizes, strict=False)))
    if not Path(spec).is_file():
        raise click.BadParameter(f"{spec!r} is neither a preset ({', '.join(PRESETS)}) nor a file")
    return Topology.load(spec)


class CannotRun(click.ClickException):
    exit_code = 2


PRESETS = sorted(presets.PRESETS)
READABLE = click.Path(exists=True, dir_okay=False)
WRITABLE = click.Path(dir_okay=False)

topology_option = click.option(
    "--topology", "-t", "spec", required=True, help="YAML file, or preset[:NODESxGPUS]."
)
baseline_option = click.option(
    "--baseline", type=READABLE, help="Run file of a healthy run on the same fabric."
)
budget_option = click.option(
    "--budget",
    default=Settings().budget,
    show_default=True,
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    help="Chance of failing a healthy fabric on the pair tests.",
)
json_option = click.option("--json", "json_path", type=WRITABLE, help="Write the report as JSON.")


@click.group()
@click.version_option(__version__, prog_name="fabricready")
def main() -> None:
    """Tell in seconds whether a GPU fabric is healthy and which link is at fault."""


@main.command()
@topology_option
@click.option("--repeats", default=40, show_default=True, type=click.IntRange(5))
@click.option("--seed", default=0, show_default=True, help="Choice and order of rank pairs.")
@click.option("--save", type=WRITABLE, help="Keep the samples, for `analyse` or as a baseline.")
@baseline_option
@budget_option
@json_option
def check(
    spec: str,
    repeats: int,
    seed: int,
    save: str | None,
    baseline: str | None,
    budget: float,
    json_path: str | None,
) -> None:
    """Test the fabric over NCCL. Start it with torchrun, one process per GPU."""
    if "LOCAL_RANK" not in os.environ:
        raise click.UsageError(
            "start this with torchrun, one process per GPU:\n"
            "  torchrun --nnodes=N --nproc-per-node=G ... -m fabricready check -t fabric.yaml"
        )
    try:
        from fabricready.nccl import NcclTimer
    except ImportError as e:
        raise CannotRun(f"{e}. In the repository, run: pip install '.[nccl]'") from None

    topo = load_topology(spec)
    schedule = default_schedule(topo, repeats, seed)
    if json_path and os.environ.get("RANK") == "0":
        # A report left by an earlier run must not pass for this one's if this one dies.
        Path(json_path).unlink(missing_ok=True)
    try:
        timer = NcclTimer(topo)
    except PlacementError as e:
        raise CannotRun(str(e)) from None
    timer.reserve(schedule)
    problems = timer.inventory()
    start = time.monotonic()
    records = run_schedule(schedule, timer)
    duration = time.monotonic() - start
    passed: bool | None = None
    if timer.process == 0:
        run = Run(
            topo.to_dict(), records, schedule.describe(), timer.environment(), problems, duration
        )
        if save:
            run.save(save)
        passed = _report(run, baseline, budget, json_path)
    passed = timer.broadcast(passed)
    timer.close()
    # torchrun reports any non-zero process as a crash, so only the first one carries the verdict.
    sys.exit(0 if passed or int(os.environ["RANK"]) else 1)


@main.command()
@click.argument("run_file", type=READABLE)
@baseline_option
@budget_option
@json_option
def analyse(run_file: str, baseline: str | None, budget: float, json_path: str | None) -> None:
    """Analyse a run saved by `check --save`. Needs no GPU."""
    try:
        run = Run.load(run_file)
    except (ValueError, KeyError, TypeError) as e:
        raise CannotRun(f"cannot read {run_file}: {e}") from None
    sys.exit(0 if _report(run, baseline, budget, json_path) else 1)


def _report(run: Run, baseline: str | None, budget: float, json_path: str | None) -> bool:
    result = report.build(run, Run.load(baseline) if baseline else None, Settings(budget=budget))
    click.echo(result.to_text())
    if json_path:
        Path(json_path).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result.passed


@main.command()
@topology_option
@click.option("--node", help="Node name in the topology. Default: matched by hostname.")
def static(spec: str, node: str | None) -> None:
    """The static check alone, for the NICs of this host."""
    topo = load_topology(spec)
    if node is None:
        node = {host: n for n, host in topo.hosts.items()}.get(socket.gethostname())
    if node not in topo.nodes:
        raise click.UsageError("pass --node, or list this host under `hosts` in the topology file")
    problems = inventory.check_node(topo, node, inventory.read_ports())
    click.echo("\n".join(problems) or "no problems")
    sys.exit(1 if problems else 0)


@main.command()
@click.argument("preset", type=click.Choice(PRESETS))
@click.option("--nodes", type=int, help="Number of nodes.")
@click.option("--gpus-per-node", type=int, help="GPUs, and NICs, per node.")
@click.option("--output", "-o", type=WRITABLE)
def topology(preset: str, nodes: int | None, gpus_per_node: int | None, output: str | None) -> None:
    """Print a preset as YAML, to edit into a description of your fabric."""
    sizes = {"nodes": nodes, "gpus_per_node": gpus_per_node}
    text = presets.build(preset, **{k: v for k, v in sizes.items() if v is not None}).to_yaml()
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        click.echo(text, nl=False)
