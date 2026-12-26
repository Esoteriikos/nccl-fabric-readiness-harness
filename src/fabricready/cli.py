"""Command line entry point."""

from __future__ import annotations

import click

from fabricready import __version__, presets
from fabricready.topology import Topology


@click.group()
@click.version_option(__version__, prog_name="fabricready")
def main() -> None:
    """Tell in seconds whether a GPU fabric is healthy and which link is at fault."""


@main.command()
def version() -> None:
    """Print the version."""
    click.echo(__version__)


@main.command()
@click.argument("preset", type=click.Choice(sorted(presets.PRESETS)))
@click.option("--nodes", default=None, type=int, help="Number of nodes.")
@click.option("--gpus-per-node", default=None, type=int, help="GPUs (and NICs) per node.")
@click.option("--output", "-o", type=click.Path(dir_okay=False), default=None)
def topology(preset: str, nodes: int | None, gpus_per_node: int | None, output: str | None) -> None:
    """Print a topology preset as YAML (or write it to a file)."""
    kwargs: dict[str, int] = {}
    if nodes is not None:
        kwargs["nodes"] = nodes
    if gpus_per_node is not None:
        kwargs["gpus_per_node"] = gpus_per_node
    text = presets.build(preset, **kwargs).to_yaml()
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            fh.write(text)
        click.echo(f"wrote {output}")
    else:
        click.echo(text, nl=False)


def load_topology(spec: str) -> Topology:
    """A preset name, optionally with NxG size (`rail-optimised:4x8`), or a YAML path."""
    name, _, size = spec.partition(":")
    if name in presets.PRESETS:
        kwargs: dict[str, int] = {}
        if size:
            n, _, g = size.partition("x")
            kwargs["nodes"] = int(n)
            if g:
                kwargs["gpus_per_node"] = int(g)
        return presets.build(name, **kwargs)
    return Topology.load(spec)
