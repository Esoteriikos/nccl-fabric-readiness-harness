"""Command line entry point."""

from __future__ import annotations

import click

from fabricready import __version__


@click.group()
@click.version_option(__version__, prog_name="fabricready")
def main() -> None:
    """Tell in seconds whether a GPU fabric is healthy and which link is at fault."""


@main.command()
def version() -> None:
    """Print the version."""
    click.echo(__version__)
