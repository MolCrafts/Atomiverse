"""The benchmark suite: what is timed next to other programs, and the results.

    python3 benchmarks/suite.py check      # both tables and the case names
    python3 benchmarks/suite.py status     # what is measured and what is missing
    python3 benchmarks/suite.py command CASE
    python3 benchmarks/suite.py add RESULT.json --reference "LAMMPS 20250722" \\
        --reference-seconds 1.84 --system "46,656 atoms"
    python3 benchmarks/suite.py draw       # the speed picture of the main README

suite.csv says what to time, results.csv holds every result, and
benchmarks/README.md explains the columns of both. This file runs no benchmark
and no other program.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import median
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITE = HERE / "suite.csv"
RESULTS = HERE / "results.csv"
PICTURES = ROOT / "docs" / "assets" / "benchmarks"

SCHEMA = "atomiverse.perf-result/2"
BACKENDS = ("cpu", "cuda")
CASE = re.compile(r"[a-z0-9]+(\.[a-z0-9]+(-[a-z0-9]+)*)+")


class Field(NamedTuple):
    """One row of the picture."""

    label: tuple[str, ...]
    areas: tuple[str, ...]  # the first word of its cases


FIELDS = (
    Field(
        ("Molecular dynamics", "and force fields"),
        ("component", "md", "minimize", "multiscale", "path", "sampling", "vibration"),
    ),
    Field(("Molecular", "quantum chemistry"), ("scf", "observe")),
    Field(("Plane-wave DFT",), ("pw",)),
    Field(("Gaussian and", "plane-wave DFT"), ("gpw",)),
    Field(("Semiempirical", "methods"), ("semiempirical",)),
)


THEMES = {
    "light": {
        "bg": "#F5F7FB",
        "ink": "#082E85",
        "soft": "#41527F",
        "line": "#D5DEF2",
        "one": "#8595BF",
        "cuda": "#0F8F7E",
    },
    "dark": {
        "bg": "#082E85",
        "ink": "#FFFFFF",
        "soft": "#C9D6F7",
        "line": "#1D449F",
        "one": "#8FA5DD",
        "cuda": "#35D0B5",
    },
}
FONT = "'Red Hat Display','Segoe UI',-apple-system,BlinkMacSystemFont,Helvetica,Arial,sans-serif"
WIDTH, LEFT, RIGHT, TOP = 880, 236, 660, 128
RADIUS, GAP = 3.4, 0.8


class Planned(NamedTuple):
    """A row of suite.csv: one thing to time."""

    case: str  # without -cpu or -cuda
    roadmap: str  # its row of the roadmap, PAGE/ID
    program: str  # the other program
    options: str  # what atv_perf run needs besides --case


class Result(NamedTuple):
    """A row of results.csv: one case on one backend next to one program."""

    case: str
    backend: str
    system: str
    threads: str
    machine: str
    seconds: str  # Atomiverse, best sample
    reference: str  # the other program and its version, on the CPU
    reference_seconds: str
    speedup: str  # reference_seconds / seconds
    commit: str
    date: str


def read(path, row_type):
    """The rows of a table, in order and without a gap in the shape."""
    with open(path, newline="", encoding="utf-8") as file:
        header, *lines = csv.reader(file)
    if tuple(header) != row_type._fields:
        raise ValueError(f"{path.name}: the columns must be {','.join(row_type._fields)}")
    for number, line in enumerate(lines, 2):
        if len(line) != len(header):
            raise ValueError(f"{path.name}:{number}: needs {len(header)} columns")
    return [row_type(*line) for line in lines]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(type(rows[0])._fields)
        table.writerows(sorted(rows))


def positive(text):
    try:
        return 0 < float(text) < math.inf
    except ValueError:
        return False


def case_ids():
    """Every case id in the sources of atv_perf, with the names that break the rule."""
    ids, wrong = set(), []
    sources = sorted(path for path in (HERE / "perf").rglob("*") if path.suffix in {".h", ".cpp", ".cu", ".cuh"})
    for path in sources:
        text = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        backends = {"catalog_cpu.cpp": ("cpu",), "catalog_cuda.cu": ("cuda",)}.get(path.name, BACKENDS)
        found = [
            f"component.{name}-{backend}"
            for name in re.findall(r'ATV_COMPONENT\(\s*"([^"]+)"', text)
            for backend in backends
        ]
        found += [f"scf.{name}-cpu" for name in re.findall(r'ATV_CALL\(\s*"([^"]+)"', text)]
        for head in re.findall(r"ATV_PERF_CASE\(\s*s,\s*\{([^,]+),", text):
            if not re.search(r"\bNAME\b", head):  # the two macros above
                found += re.findall(r'"([^"]+)"', head)
        for name in found:
            case, _, backend = name.rpartition("-")
            if backend not in BACKENDS or not CASE.fullmatch(case):
                wrong.append(f"{path.relative_to(ROOT)}: {name!r} is not AREA.NAME-cpu or AREA.NAME-cuda")
        ids.update(found)
    return ids, wrong


def roadmap_ids():
    """PAGE/ID of every row of the roadmap, as `molci roadmap find` prints them."""
    ids = set()
    for page in (ROOT / "docs" / "roadmap").glob("*.md"):
        for line in page.read_text(encoding="utf-8").splitlines():
            if line.startswith("|"):  # the name is not always the first column
                ids |= {f"{page.stem}/{slug(cell)}" for cell in line.split("|")}
    return ids


def slug(name):
    return re.sub(r"[^\w]+", "-", name.casefold()).strip("-")


def check():
    """Everything wrong with the two tables and the case names."""
    suite, results = read(SUITE, Planned), read(RESULTS, Result)
    _, wrong = case_ids()
    areas = {area for field in FIELDS for area in field.areas}
    roadmap = roadmap_ids()
    for row in suite:
        if not CASE.fullmatch(row.case) or row.case.split(".")[0] not in areas or row.case.endswith(BACKENDS):
            wrong.append(f"suite.csv: {row.case!r} is not AREA.NAME with a known area and without a backend")
        if row.roadmap not in roadmap:
            wrong.append(f"suite.csv: {row.case}: the roadmap has no row {row.roadmap!r}")
        if not row.program:
            wrong.append(f"suite.csv: {row.case}: needs a program")
    programs = {row.case: row.program for row in suite}
    for row in results:
        name = f"results.csv: {row.case} on {row.backend}"
        if row.case not in programs:
            wrong.append(f"{name}: add the case to suite.csv first")
        elif not f"{row.reference} ".startswith(f"{programs[row.case]} "):
            wrong.append(f"{name}: suite.csv compares with {programs[row.case]}, not {row.reference!r}")
        if row.backend not in BACKENDS:
            wrong.append(f"{name}: the backend is cpu or cuda")
        try:
            date.fromisoformat(row.date)
        except ValueError:
            wrong.append(f"{name}: the date must be YYYY-MM-DD")
        if not positive(row.speedup):
            wrong.append(f"{name}: speedup must be above 0")
        # Before 2026-12-30 only the ratio was kept; see README.md.
        elif row.seconds or row.reference_seconds or row.date > "2026-12-29":
            if not all((positive(row.seconds), positive(row.reference_seconds), row.system, row.threads, row.machine)):
                wrong.append(f"{name}: needs system, threads, machine and both times")
            elif not math.isclose(
                float(row.speedup), float(row.reference_seconds) / float(row.seconds), rel_tol=0.01, abs_tol=0.006
            ):
                wrong.append(f"{name}: speedup is not reference_seconds / seconds")
    for path, keys in (
        (SUITE, [row.case for row in suite]),
        (RESULTS, [(row.case, row.backend) for row in results]),
    ):
        wrong += [f"{path.name}: {key} is there twice" for key, count in Counter(keys).items() if count > 1]
    return wrong


def status():
    """One line per case: which backends have a native case and a result."""
    suite, (ids, _) = read(SUITE, Planned), case_ids()
    results = {(row.case, row.backend): row for row in read(RESULTS, Result)}

    def cell(case, backend):
        native = "case" if f"{case}-{backend}" in ids else "-"
        row = results.get((case, backend))
        kind = "-" if row is None else f"{row.speedup}x" if row.seconds else f"{row.speedup}x (ratio only)"
        return f"{native:5}{kind:20}"

    print(f"{'':42}{'cpu':25}{'cuda':25}program")
    for row in suite:
        print(f"{row.case:42}{cell(row.case, 'cpu')}{cell(row.case, 'cuda')}{row.program}")
    for backend in BACKENDS:
        native = sum(f"{row.case}-{backend}" in ids for row in suite)
        timed = [results[row.case, backend] for row in suite if (row.case, backend) in results]
        print(
            f"{backend}: {len(suite)} planned, {native} with a native case, {len(timed)} with a result, "
            f"{sum(bool(row.seconds) for row in timed)} of them in seconds"
        )


def command(case):
    """The atv_perf calls of one case of the suite."""
    row = next((row for row in read(SUITE, Planned) if row.case == case), None)
    if row is None:
        raise ValueError(f"{case} is not in suite.csv")
    names = [f"{case}-{backend}" for backend in BACKENDS if f"{case}-{backend}" in case_ids()[0]]
    if not names:
        raise ValueError(f"{case} has no native case yet; add an ATV_PERF_CASE or a catalog row")
    # --threads sets both OpenMP and OpenBLAS. Preserve independent counts
    # when the case specifies them in the environment.
    options = row.options.split()
    env = []
    while options and "=" in options[0] and not options[0].startswith("--"):
        env.append(options.pop(0))
    if "--threads" not in options and not any(item.startswith("OMP_NUM_THREADS=") for item in env):
        options.extend(["--threads", "8"])
    for name in names:
        print(*env, "atv_perf", "run", "--case", name, *options, "--json", f"{name}.json")


def add(path, reference, reference_seconds, system):
    """Turn a result of atv_perf into a row of results.csv, in place of the old one."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(document, list):
        if len(document) != 1:
            raise ValueError(f"{path}: holds {len(document)} results; give a file with one")
        document = document[0]
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: is not {SCHEMA}")
    if document["status"] != "ok":
        raise ValueError(f"{path}: the run ended with {document['status']}: {document['reason']}")
    if document["profiled"] or document["timing"] != "off":
        raise ValueError(f"{path}: was profiled; time it again without")
    if document["build"]["dirty"]:
        raise ValueError(f"{path}: the build had uncommitted changes")
    if len(document["samples"]) < 5:
        raise ValueError(f"{path}: needs five samples")
    if not any(check["kind"] in ("oracle", "cpu_twin") for check in document["checks"]):
        print(f"{path}: checked by invariants only; compare the values of both programs yourself", file=sys.stderr)
    case, backend = document["case"]["id"].rsplit("-", 1)
    program = next((row.program for row in read(SUITE, Planned) if row.case == case), None)
    if program is None:
        raise ValueError(f"{case}: add it to suite.csv first")
    if not f"{reference} ".startswith(f"{program} "):
        raise ValueError(f"{case}: suite.csv compares with {program}, not {reference!r}")
    if not 0 < reference_seconds < math.inf:
        raise ValueError("--reference-seconds must be above 0")
    threads = document["host"]["omp_threads"]
    if not threads:
        raise ValueError(f"{path}: run it with --threads")
    best = min(document["samples"], key=lambda sample: sample["seconds"])
    device = document["device"]
    row = Result(
        case=case,
        backend=backend,
        system=system,
        threads=str(threads),
        machine=" + ".join(part for part in (document["host"]["cpu_model"], device and device["name"]) if part),
        seconds=f"{best['seconds']:.6g}",
        reference=reference,
        reference_seconds=f"{reference_seconds:.6g}",
        speedup=f"{reference_seconds / best['seconds']:.2f}",
        commit=document["build"]["git_sha"][:9],
        date=datetime.fromtimestamp(best["end_unix_s"], UTC).date().isoformat(),
    )
    rows = [old for old in read(RESULTS, Result) if (old.case, old.backend) != (case, backend)]
    write(RESULTS, [*rows, row])
    print(f"{case} on {backend}: {row.speedup}x {reference}")


def swarm(values, x_of):
    """Dots at their x, moved up or down until none touch; and half the height."""
    placed = []
    for value in values:
        x, step = x_of(value), 0
        while True:
            y = (step + 1) // 2 * 1.5 * (1 if step % 2 else -1)
            if all((x - a) ** 2 + (y - b) ** 2 >= (2 * RADIUS + GAP) ** 2 for a, b in placed):
                break
            step += 1
        placed.append((x, y))
    return placed, max((abs(y) for _, y in placed), default=0) + RADIUS


def speeds(rows, backend, areas=None):
    """The speedups on a backend, slowest first; of some areas only if given."""
    return sorted(
        float(row.speedup)
        for row in rows
        if row.backend == backend and (areas is None or row.case.split(".")[0] in areas)
    )


def picture(rows, theme):
    """The speed picture as SVG text: one dot is one result."""
    color = THEMES[theme]
    every = speeds(rows, "cpu") + speeds(rows, "cuda")
    low, high = math.log(min(0.8, *every) * 0.93), math.log(max(every) * 1.12)

    def x_of(value):
        return LEFT + (math.log(value) - low) / (high - low) * (RIGHT - LEFT)

    def text(x, y, words, size, weight=500, fill="ink", anchor="start"):
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color[fill]}" text-anchor="{anchor}">{words}</text>'
        )

    middle = {backend: median(speeds(rows, backend)) for backend in BACKENDS}
    title = f"{middle['cpu']:.1f}× the speed of other programs on CPU, {middle['cuda']:.1f}× on GPU"
    body, y = [], TOP
    for label, areas in FIELDS:
        mine = [row for row in rows if row.case.split(".")[0] in areas]
        if not mine:
            continue
        lanes = [(b, speeds(mine, b), *swarm(speeds(mine, b), x_of)) for b in BACKENDS]
        lanes = [lane for lane in lanes if lane[1]]
        height = max(sum(2 * half + 12 for *_, half in lanes) + 10, 74)
        if y > TOP:
            body.append(f'<path d="M36 {y:.1f}H{WIDTH - 36}" stroke="{color["line"]}"/>')
        centre = y + height / 2
        others = Counter(re.sub(r" [\d.]+$", "", row.reference) for row in mine)
        lines = [(words, 16, 700, "ink") for words in label]
        lines.append((", ".join(name for name, _ in others.most_common(2)), 13, 500, "soft"))
        for i, (words, size, weight, fill) in enumerate(lines):
            body.append(text(36, centre + 5 + (i - (len(lines) - 1) / 2) * 19, words, size, weight, fill))
        at = y + (height - sum(2 * half + 12 for *_, half in lanes)) / 2
        for backend, values, dots, half in lanes:
            lane = at + half + 6
            at += 2 * half + 12
            fill = color["ink" if backend == "cpu" else "cuda"]
            body += [
                f'<circle cx="{a:.1f}" cy="{lane + b:.1f}" r="{RADIUS}" fill="{fill}" fill-opacity=".8"/>'
                for a, b in dots
            ]
            if len(values) > 2:
                body.append(
                    f'<path d="M{x_of(median(values)):.1f} {lane - 13:.1f}v26" stroke="{fill}" stroke-width="2.5"/>'
                )
            column = 706 if backend == "cpu" else 786
            body.append(text(column, centre + 1, f"{median(values):.1f}×", 19, 800))
            body.append(text(column, centre + 19, f"{len(values)} case{'s' * (len(values) > 1)}", 13, fill="soft"))
        y += height
    grid = []
    for tick in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        if math.log(tick) < high:
            stroke = f'stroke="{color["one"]}" stroke-width="1.8"' if tick == 1 else f'stroke="{color["line"]}"'
            grid.append(f'<path d="M{x_of(tick):.1f} {TOP}V{y:.1f}" {stroke}/>')
            grid.append(text(x_of(tick), y + 22, "same" if tick == 1 else f"{tick}×", 13, fill="soft", anchor="middle"))
    keys = [
        f'<circle cx="{x}" cy="{TOP - 21}" r="5" fill="{color[fill]}"/>' + text(x + 11, TOP - 15, words, 16, 700)
        for x, fill, words in ((711, "ink", "CPU"), (791, "cuda", "GPU"))
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y + 46:.0f}" width="{WIDTH}" height="{y + 46:.0f}" '
        f'role="img" aria-label="{title}" font-family="{FONT}">'
        f'<rect width="{WIDTH}" height="{y + 46:.0f}" rx="20" fill="{color["bg"]}"/>'
        + text(36, 62, title, 26, 800)
        + "".join(keys + grid + body)
        + "</svg>\n"
    )


def draw():
    rows = read(RESULTS, Result)
    PICTURES.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (PICTURES / f"speed-{theme}.svg").write_text(picture(rows, theme), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="check both tables and the case names")
    actions.add_parser("status", help="what is measured and what is missing")
    actions.add_parser("draw", help="draw the speed picture of the main README")
    actions.add_parser("command", help="the atv_perf calls of one case").add_argument("case")
    adding = actions.add_parser("add", help="turn a result of atv_perf into a row of results.csv")
    adding.add_argument("result", help="the file atv_perf wrote with --json")
    adding.add_argument("--reference", required=True, help="the other program and its version")
    adding.add_argument("--reference-seconds", required=True, type=float, help="its best time for the same work")
    adding.add_argument("--system", required=True, help="the input, in a few words")
    given = parser.parse_args()
    try:
        if given.action == "status":
            status()
        elif given.action == "command":
            command(given.case)
        else:
            if given.action == "add":
                add(given.result, given.reference, given.reference_seconds, given.system)
            if wrong := check():
                sys.exit("\n".join(wrong))
            if given.action == "draw":
                draw()
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
