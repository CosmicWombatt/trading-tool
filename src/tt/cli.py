"""Command-line entry point for tt."""

from importlib.metadata import version
from typing import Annotated

import typer

app = typer.Typer()
data = typer.Typer(help="Fetch, build, check and inspect curated data.")
app.add_typer(data, name="data")


def _show_version(requested: bool) -> None:
    if requested:
        typer.echo(f"tt {version('tt')}")
        raise typer.Exit()


@app.callback()
def _root(
    show_version: Annotated[
        bool, typer.Option("--version", callback=_show_version, is_eager=True)
    ] = False,
) -> None:
    """Personal market analysis tools."""


def main() -> None:
    app()
