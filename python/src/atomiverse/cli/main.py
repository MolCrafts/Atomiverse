"""``python -m atomiverse`` — native build stages **and** script launch.

Native build pipeline (pip owns the install)::

    python -m atomiverse config md pw --mpi --src /path/to/Atomiverse
    python -m atomiverse compile -j 8     # pip wheel → native wheel
    python -m atomiverse install          # pip install of that wheel

Run a user script (no cmake)::

    python -m atomiverse run md_lj_argon.py
    python -m atomiverse md_lj_argon.py          # implicit, if not a subcommand

``--mpi``, ``--real-storage``, … are **global** config options (not per-module).
Modules are positional: ``config md pw``.
"""

from __future__ import annotations

import runpy
import sys
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from atomiverse.cli.build import run_compile, run_config, run_install_stage
from atomiverse.cli.config import (
    MODULE_TO_DEFINE,
    ConfigError,
    InstallConfig,
    apply_cli_modules,
    load_toml_config,
    merge_unbound_cli,
    validate_mode,
)
from atomiverse.cli.source import resolve_source
from atomiverse.cli.status import run_status

_BUILD_COMMANDS = frozenset({"config", "compile", "install", "status", "run"})

app = typer.Typer(
    name="atomiverse",
    help=(
        "Atomiverse native build CLI (config → compile → install, via pip). "
        "Pure-Python wheels ship without the C++ extension."
    ),
    add_completion=False,
    no_args_is_help=False,
    invoke_without_command=True,
)


class RealPrecision(StrEnum):
    float = "float"
    double = "double"


class IdSize(StrEnum):
    bigbig = "bigbig"
    smallbig = "smallbig"


def _print_banner() -> None:
    try:
        from atomiverse import __version__
    except Exception:  # pragma: no cover
        __version__ = "unknown"
    print(f"atomiverse {__version__}")
    print()
    print("Native build from a source checkout (raw pip/cmake output is streamed):")
    print("  python -m atomiverse config md pw --mpi --src /path/to/Atomiverse")
    print("  python -m atomiverse compile -j 8")
    print("  python -m atomiverse install")
    print("  python -m atomiverse status")
    print()
    print("Run a Python script (molpy.Frame + atomiverse drivers):")
    print("  python -m atomiverse run script.py")
    print("  python -m atomiverse script.py")
    print()
    print("Or from a TOML recipe:")
    print("  python -m atomiverse config --config build.toml --src /path/to/Atomiverse")
    print()
    print("Run `python -m atomiverse --help` for full options.")


def _global_options(
    mpi: bool | None,
    real_storage: RealPrecision | None,
    real_work: RealPrecision | None,
    id_size: IdSize | None,
) -> dict:
    return {
        "mpi": mpi,
        "real_storage": real_storage.value if real_storage is not None else None,
        "real_work": real_work.value if real_work is not None else None,
        "id_size": id_size.value if id_size is not None else None,
    }


@app.callback(invoke_without_command=True)
def _root(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="print the installed atomiverse package version and exit",
        ),
    ] = False,
) -> None:
    if version:
        from atomiverse.cli.source import package_version

        try:
            typer.echo(package_version())
        except ConfigError:
            from atomiverse import __version__

            typer.echo(__version__)
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        _print_banner()
        raise typer.Exit(0)


@app.command("config")
def config_cmd(
    modules: Annotated[
        list[str] | None,
        typer.Argument(
            help=(
                "product modules to enable: md, minimize, mc, evaluate, vib, path, "
                "hf, pw, gpw, am1, cuda, hip, kspace, class2, potentials, neighbor"
            ),
            metavar="MODULE",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="unified TOML recipe (XOR with positional modules)",
            exists=False,
            dir_okay=False,
        ),
    ] = None,
    mpi: Annotated[
        bool | None,
        typer.Option(
            "--mpi/--no-mpi",
            help="global: enable MPI (ATV_USE_MPI) — not a per-module option",
        ),
    ] = None,
    real_storage: Annotated[
        RealPrecision | None,
        typer.Option(
            "--real-storage",
            help="global: ATV_REAL_STORAGE",
        ),
    ] = None,
    real_work: Annotated[
        RealPrecision | None,
        typer.Option(
            "--real-work",
            help="global: ATV_REAL_WORK",
        ),
    ] = None,
    id_size: Annotated[
        IdSize | None,
        typer.Option(
            "--id-size",
            help="global: ATV_ID_SIZE",
        ),
    ] = None,
    cuda: Annotated[
        bool,
        typer.Option(
            "--cuda",
            help="enable CUDA (ATV_BUILD_CUDA); combines with --hf and --mpi",
        ),
    ] = False,
    hip: Annotated[
        bool,
        typer.Option(
            "--hip",
            help="enable AMD HIP (ATV_BUILD_HIP)",
        ),
    ] = False,
    hf: Annotated[
        bool,
        typer.Option(
            "--hf",
            help=(
                "enable Gaussian SCF — molecular Hartree-Fock / Kohn-Sham DFT, "
                "ATV_BUILD_HF; the flag spelling of the `hf` module"
            ),
        ),
    ] = False,
    src: Annotated[
        Path | None,
        typer.Option(
            "--src",
            help="Atomiverse checkout root (with a local molpy checkout)",
            exists=False,
            file_okay=False,
            dir_okay=True,
        ),
    ] = None,
    define: Annotated[
        list[str] | None,
        typer.Option(
            "-D",
            "--define",
            help="unbound CMake -D KEY=VALUE (bound keys rejected)",
        ),
    ] = None,
    build_dir: Annotated[
        Path | None,
        typer.Option(
            "--build-dir",
            help="build directory (default: <src>/build-python)",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="print the resolved defines and compile command; record nothing",
        ),
    ] = False,
) -> None:
    """Resolve modules into CMake defines and record the native build."""
    mod_list = list(modules or [])
    if hf and "hf" not in mod_list:
        # --hf is the flag spelling of the `hf` product module.
        mod_list.append("hf")
    if cuda and "cuda" not in mod_list:
        mod_list.append("cuda")
    if hip and "hip" not in mod_list:
        mod_list.append("hip")
    for m in mod_list:
        if m not in MODULE_TO_DEFINE:
            typer.echo(
                f"error: unknown module {m!r}; known: {sorted(MODULE_TO_DEFINE)}",
                err=True,
            )
            raise typer.Exit(2)

    cli_options = _global_options(mpi, real_storage, real_work, id_size)
    has_cli_options = any(v is not None for v in cli_options.values())

    try:
        validate_mode(
            config_path=str(config) if config is not None else None,
            modules=mod_list,
            hf=hf,
            has_cli_options=has_cli_options,
        )
        if config is not None:
            cfg = load_toml_config(config)
            # Allow global CLI overrides on top of TOML only when no XOR conflict
            # — validate_mode already forbids mixing modules; for pure --config
            # with global flags, fold globals in.
            if has_cli_options:
                apply_cli_modules(cfg, [], options=cli_options)
        else:
            cfg = InstallConfig()
            apply_cli_modules(cfg, mod_list, options=cli_options)
        if define:
            merge_unbound_cli(cfg, define)
        if src is None:
            raise ConfigError("config requires --src /path/to/Atomiverse (a source checkout)")
        source = resolve_source(str(src))
        code = run_config(
            cfg,
            source,
            build_dir=build_dir,
            dry_run=dry_run,
        )
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if code != 0:
        raise typer.Exit(code)


@app.command("compile")
def compile_cmd(
    jobs: Annotated[
        int | None,
        typer.Option(
            "-j",
            "--jobs",
            help="parallel build jobs (CMAKE_BUILD_PARALLEL_LEVEL)",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="print the pip wheel command without running it",
        ),
    ] = False,
) -> None:
    """Build the native wheel (``pip wheel`` → CMake). Streams raw output."""
    try:
        code = run_compile(jobs=jobs, dry_run=dry_run)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if code != 0:
        raise typer.Exit(code)


@app.command("install")
def install_cmd(
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="print the pip install command without running it",
        ),
    ] = False,
) -> None:
    """Install the native wheel into this environment (``pip install``).

    Requires a prior successful ``config`` + ``compile``.
    """
    try:
        code = run_install_stage(dry_run=dry_run)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if code != 0:
        raise typer.Exit(code)


@app.command("status")
def status_cmd() -> None:
    """Show the installed extension's modules and the active build."""
    code = run_status()
    if code != 0:
        raise typer.Exit(code)


def run_user_script(script: str, extra: Sequence[str]) -> int:
    """Execute a user Python script as ``__main__`` (no cmake)."""
    path = Path(script)
    if not path.is_file():
        typer.echo(f"error: script not found: {script}", err=True)
        return 2
    sys.argv = [str(path), *list(extra)]
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 1
    return 0


@app.command("run")
def run_cmd(
    script: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    extra: Annotated[
        list[str] | None,
        typer.Argument(
            help="arguments forwarded to the script as sys.argv[1:]",
        ),
    ] = None,
) -> None:
    """Run a Python script (the compute path). Frame currency is molpy.Frame."""
    code = run_user_script(str(script), extra or [])
    if code != 0:
        raise typer.Exit(code)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for tests and ``python -m atomiverse``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and not args[0].startswith("-") and args[0] not in _BUILD_COMMANDS:
        return run_user_script(args[0], args[1:])
    try:
        result = app(args=args, standalone_mode=False)
        if isinstance(result, int):
            return result
        return 0
    except typer.Exit as exc:
        code = getattr(exc, "exit_code", None)
        if code is None:
            code = getattr(exc, "code", 0)
        return int(code) if code is not None else 0
    except SystemExit as exc:  # pragma: no cover
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
