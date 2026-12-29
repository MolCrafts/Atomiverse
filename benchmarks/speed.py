"""Draw the speed picture of the README from speed.csv.

    python3 benchmarks/speed.py            # check the table and draw
    python3 benchmarks/speed.py --check    # check the table only

One dot is one row: how many times as fast as the other program. The columns
and what may become a row are in benchmarks/README.md.
"""

import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TABLE = HERE / "speed.csv"
OUT = HERE.parent / "docs" / "assets" / "benchmarks"

COLUMNS = ["case", "field", "reference", "system", "threads", "cpu", "gpu"]
FIELDS = {  # in the order of the picture, with the two lines of its label
    "Molecular dynamics and force fields": ("Molecular dynamics", "and force fields"),
    "Molecular quantum chemistry": ("Molecular", "quantum chemistry"),
    "Plane-wave DFT": ("Plane-wave DFT",),
    "Gaussian and plane-wave DFT": ("Gaussian and", "plane-wave DFT"),
    "Semiempirical methods": ("Semiempirical", "methods"),
}
THEMES = {
    "light": {
        "bg": "#F5F7FB",
        "ink": "#082E85",
        "soft": "#41527F",
        "line": "#D5DEF2",
        "one": "#8595BF",
        "gpu": "#0F8F7E",
    },
    "dark": {
        "bg": "#082E85",
        "ink": "#FFFFFF",
        "soft": "#C9D6F7",
        "line": "#1D449F",
        "one": "#8FA5DD",
        "gpu": "#35D0B5",
    },
}
FONT = "'Red Hat Display','Segoe UI',-apple-system,BlinkMacSystemFont,Helvetica,Arial,sans-serif"
WIDTH, LEFT, RIGHT, TOP = 880, 236, 660, 128
RADIUS, GAP = 3.4, 0.8


def read(path=TABLE):
    """Rows of the table, with `cpu` and `gpu` as numbers or None."""
    with open(path, newline="", encoding="utf-8") as file:
        table = csv.DictReader(file)
        if table.fieldnames != COLUMNS:
            raise ValueError(f"the columns must be {','.join(COLUMNS)}")
        rows = list(table)
    for row in rows:
        name = row["case"]
        if None in row or None in row.values():
            raise ValueError(f"{name}: needs {len(COLUMNS)} columns")
        if row["field"] not in FIELDS:
            raise ValueError(f"{name}: unknown field {row['field']!r}")
        if not name or not row["reference"]:
            raise ValueError(f"{name or 'a row'}: needs a case and a reference program")
        for backend in ("cpu", "gpu"):
            row[backend] = float(row[backend]) if row[backend] else None
            if row[backend] is not None and not 0 < row[backend] < math.inf:
                raise ValueError(f"{name}: {backend} must be above 0")
        if row["cpu"] is None and row["gpu"] is None:
            raise ValueError(f"{name}: needs a speed")
    keys = [(row["field"], row["case"]) for row in rows]
    if keys != sorted(keys):
        raise ValueError("sort the rows by field, then case")
    twice = [name for name, count in Counter(row["case"] for row in rows).items() if count > 1]
    if twice:
        raise ValueError(f"one row per case: {', '.join(twice)}")
    return rows


def speeds(rows, backend):
    return sorted(row[backend] for row in rows if row[backend] is not None)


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


def draw(rows, theme):
    """The picture as SVG text."""
    color = THEMES[theme]
    every = speeds(rows, "cpu") + speeds(rows, "gpu")
    low, high = math.log(min(0.8, *every) * 0.93), math.log(max(every) * 1.12)

    def x_of(value):
        return LEFT + (math.log(value) - low) / (high - low) * (RIGHT - LEFT)

    def text(x, y, words, size, weight=500, fill="ink", anchor="start"):
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color[fill]}" text-anchor="{anchor}">{words}</text>'
        )

    middle = {backend: median(speeds(rows, backend)) for backend in ("cpu", "gpu")}
    title = f"{middle['cpu']:.1f}× the speed of other programs on CPU, {middle['gpu']:.1f}× on GPU"
    body, y = [], TOP
    for field, label in FIELDS.items():
        mine = [row for row in rows if row["field"] == field]
        if not mine:
            continue
        lanes = [(b, speeds(mine, b), *swarm(speeds(mine, b), x_of)) for b in ("cpu", "gpu")]
        lanes = [lane for lane in lanes if lane[1]]
        height = max(sum(2 * half + 12 for *_, half in lanes) + 10, 74)
        if y > TOP:
            body.append(f'<path d="M36 {y:.1f}H{WIDTH - 36}" stroke="{color["line"]}"/>')
        centre = y + height / 2
        others = Counter(re.sub(r" [\d.]+$", "", row["reference"]) for row in mine)
        lines = [(words, 16, 700, "ink") for words in label]
        lines.append((", ".join(name for name, _ in others.most_common(2)), 13, 500, "soft"))
        for i, (words, size, weight, fill) in enumerate(lines):
            body.append(text(36, centre + 5 + (i - (len(lines) - 1) / 2) * 19, words, size, weight, fill))
        at = y + (height - sum(2 * half + 12 for *_, half in lanes)) / 2
        for backend, values, dots, half in lanes:
            lane = at + half + 6
            at += 2 * half + 12
            fill = color["ink" if backend == "cpu" else "gpu"]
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
        for x, fill, words in ((711, "ink", "CPU"), (791, "gpu", "GPU"))
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y + 46:.0f}" width="{WIDTH}" height="{y + 46:.0f}" '
        f'role="img" aria-label="{title}" font-family="{FONT}">'
        f'<rect width="{WIDTH}" height="{y + 46:.0f}" rx="20" fill="{color["bg"]}"/>'
        + text(36, 62, title, 26, 800)
        + "".join(keys + grid + body)
        + "</svg>\n"
    )


def main(arguments):
    if arguments not in ([], ["--check"]):
        sys.exit(__doc__)
    try:
        rows = read()
    except ValueError as error:
        sys.exit(f"{TABLE.name}: {error}")
    if arguments:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (OUT / f"speed-{theme}.svg").write_text(draw(rows, theme), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
