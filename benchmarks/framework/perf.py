"""atv_perf results: run wrapper, statistics, eligibility and verdicts.

The native harness (benchmarks/perf/harness, one `atv_perf` executable) writes
raw facts only, schema `atomiverse.perf-result/1`: samples, checks, metrics and
device/host/build fingerprints. This module adds what a single process cannot
see (GPU clock and throttle observations from `nvidia-smi`, the binary hash,
the source identity), computes per-result statistics (n, median, MAD, min,
max, seeded bootstrap 95% CI of the median), and compares two results:

* a pair is **ineligible** (reason recorded, no ratio) when a check failed or
  the run errored, fewer than five samples exist, GPU model / compute
  capability / driver major differ, precision mode or REAL_* differ, or the
  GPU clock was not stable (SM clock moved by more than 5% or a throttle
  reason was active under load);
* a pair without a `cpu_twin` or `oracle` check is **unverified** (raw times,
  no ratio);
* otherwise r = median_B / median_A with a bootstrap CI over both sample
  sets: **regressed** when CI_low > 1 + t and |median_B - median_A| > floor,
  **improved** when CI_high < 1 - t (same floor), **unchanged** when the CI
  lies inside [1 - t, 1 + t], **inconclusive** otherwise. t is the case's
  declared threshold, the floor its declared noise floor.
"""

from __future__ import annotations

import fnmatch
import json
import os
import random
import statistics as stats
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from .provenance import file_hash, source_info

RESULT_SCHEMA = "atomiverse.perf-result/1"
COMPARISON_SCHEMA = "atomiverse.perf-comparison/1"
MIN_SAMPLES = 5
CLOCK_TOLERANCE = 0.05
BOOTSTRAP_DRAWS = 2000
SEED = 20261223

# nvidia-smi clocks_event_reasons bits. Idle, the application-clock setting
# and the display-clock setting are configuration, not contamination.
EVENT_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}
BENIGN_REASONS = 0x1 | 0x2 | 0x100
SMI_FIELDS = (
    "name",
    "uuid",
    "compute_cap",
    "clocks.sm",
    "clocks.max.sm",
    "clocks.mem",
    "power.limit",
    "persistence_mode",
    "temperature.gpu",
    "clocks_event_reasons.active",
    "utilization.gpu",
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sample(Strict):
    seconds: float
    units: float = Field(gt=0)
    unit: str
    start_unix_s: float
    end_unix_s: float


class Check(Strict):
    name: str
    kind: Literal["oracle", "cpu_twin", "invariant"]
    value: float | None
    reference: float | None = None
    bound: float | None = None
    atol: float | None = None
    rtol: float | None = None
    unit: str
    passed: bool = Field(alias="pass")
    source: str | None = None
    justification: str | None = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class MetricValue(Strict):
    value: float | None
    unit: str


class Params(Strict):
    size: int | None
    steps: int | None
    warmup: int
    repeats: int
    threads: int
    # every --param KEY=VALUE the case read, defaults included
    options: dict[str, str] = Field(default_factory=dict)


class CaseRef(Strict):
    id: str
    variant: str
    backend: Literal["cpu", "cuda"]
    scope: Literal["warm_e2e", "steady_loop", "kernel", "difference"]
    summary: str
    params: Params
    threshold: float = Field(gt=0, lt=1)
    floor_seconds: float = Field(ge=0)


class Device(Strict):
    index: int
    name: str
    uuid: str
    pci_bus_id: str
    cc: str
    sm_count: int
    memory_bytes: int
    cuda_runtime: int
    cuda_driver: int
    sass_embedded: bool | None
    ecc: bool


class Host(Strict):
    cpu_model: str | None
    logical_cpus: int
    omp_threads: int | None
    openblas_threads: int | None
    threads_pinned: bool


class Build(Strict):
    git_sha: str | None
    dirty: bool | None
    build_type: str
    cuda_architectures: str | None
    cuda_prec_mode: str | None
    real_storage: str
    real_work: str
    id_size: str
    mpi: bool
    domains: dict[str, bool]
    cxx: str
    nvcc: str | None


class GpuSnapshot(Strict):
    """One nvidia-smi row; None where the driver reports N/A."""

    time: float
    name: str
    uuid: str
    compute_cap: str | None
    clocks_sm: float | None
    clocks_max_sm: float | None
    clocks_mem: float | None
    power_limit: float | None
    persistence_mode: str | None
    temperature: float | None
    event_reasons: int | None
    utilization: float | None


class GpuClocks(Strict):
    before: GpuSnapshot
    after: GpuSnapshot
    during: list[GpuSnapshot]


class Statistics(Strict):
    n: int
    unit: str
    units_per_sample: float
    median_s: float
    mad_s: float
    min_s: float
    max_s: float
    ci_low_s: float | None
    ci_high_s: float | None
    median_per_unit_s: float


class PerfResult(Strict):
    """One case and variant: the raw atv_perf object plus what Python adds."""

    schema_: Literal["atomiverse.perf-result/1"] = Field(alias="schema")
    case: CaseRef
    status: Literal["ok", "wrong_answer", "error"]
    reason: str | None
    timing: Literal["off", "components", "scopes", "trace"]
    profiled: bool
    samples: list[Sample]
    checks: list[Check]
    metrics: dict[str, MetricValue]
    device: Device | None
    host: Host
    build: Build
    profile: dict | None
    artifacts: dict[str, str]
    # Added by the Python wrapper.
    binary_sha256: str | None = None
    source: dict | None = None
    gpu_clocks: GpuClocks | None = None
    statistics: Statistics | None = None
    environment: dict[str, str] = {}

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def key(self) -> tuple:
        p = self.case.params
        return (
            self.case.id,
            self.case.variant,
            self.case.backend,
            p.size,
            p.steps,
            p.warmup,
            p.threads,
            tuple(sorted(p.options.items())),
        )

    def dump(self) -> dict:
        return self.model_dump(mode="json", by_alias=True)


Verdict = Literal["regressed", "improved", "unchanged", "inconclusive", "ineligible", "unverified"]


class ComparisonRow(Strict):
    case: str
    variant: str
    backend: str
    params: dict
    verdict: Verdict
    reason: str | None
    threshold: float
    floor_seconds: float
    n_a: int
    n_b: int
    median_a_s: float | None
    median_b_s: float | None
    ratio: float | None
    ci_low: float | None
    ci_high: float | None


class PerfComparison(Strict):
    schema_: Literal["atomiverse.perf-comparison/1"] = Field(alias="schema", default=COMPARISON_SCHEMA)
    a: list[str]
    b: list[str]
    seed: int
    rows: list[ComparisonRow]

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ───────────────────────────────────────────────────────────── statistics ──


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_median_ci(values: list[float], seed: int = SEED, draws: int = BOOTSTRAP_DRAWS) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    meds = sorted(stats.median(rng.choices(values, k=n)) for _ in range(draws))
    return _percentile(meds, 0.025), _percentile(meds, 0.975)


def bootstrap_ratio_ci(
    a: list[float], b: list[float], seed: int = SEED, draws: int = BOOTSTRAP_DRAWS
) -> tuple[float, float]:
    """95% CI of median(B) / median(A), resampling both sets."""
    rng = random.Random(seed)
    ratios = sorted(
        stats.median(rng.choices(b, k=len(b))) / stats.median(rng.choices(a, k=len(a))) for _ in range(draws)
    )
    return _percentile(ratios, 0.025), _percentile(ratios, 0.975)


def summarize(samples: list[Sample], seed: int = SEED) -> Statistics:
    if not samples:
        raise ValueError("no samples to summarize")
    seconds = [s.seconds for s in samples]
    units = {s.units for s in samples}
    if len(units) != 1 or len({s.unit for s in samples}) != 1:
        raise ValueError("samples of one result must cover the same units")
    med = stats.median(seconds)
    ci = bootstrap_median_ci(seconds, seed) if len(seconds) > 1 else (None, None)
    return Statistics(
        n=len(seconds),
        unit=samples[0].unit,
        units_per_sample=samples[0].units,
        median_s=med,
        mad_s=stats.median(abs(x - med) for x in seconds),
        min_s=min(seconds),
        max_s=max(seconds),
        ci_low_s=ci[0],
        ci_high_s=ci[1],
        median_per_unit_s=med / samples[0].units,
    )


# ─────────────────────────────────────────────────────────── eligibility ──


def reasons_named(bits: int) -> list[str]:
    return [name for bit, name in EVENT_REASONS.items() if bits & bit] or [f"0x{bits:x}"]


def loaded_samples(r: PerfResult) -> list[GpuSnapshot]:
    """nvidia-smi readings taken while a timed sample ran and the GPU was not
    idle. The sampler watches the whole process; setup (context creation, CPU
    twin, warm-up) and, after a merge, the other side's rounds are not what
    the samples measured. Back-to-back samples make their intervals contiguous."""
    return [
        s
        for s in r.gpu_clocks.during
        if any(x.start_unix_s <= s.time <= x.end_unix_s for x in r.samples)
        and s.event_reasons is not None
        and not s.event_reasons & 0x1
        and s.clocks_sm
    ]


def clock_problems(r: PerfResult) -> tuple[list[str], float | None]:
    """Contamination of one CUDA result, and its median loaded SM clock."""
    if r.gpu_clocks is None:
        return ["no GPU clock record (run through python -m benchmarks perf run)"], None
    if r.device is not None and r.gpu_clocks.before.uuid != r.device.uuid:
        return [f"nvidia-smi watched {r.gpu_clocks.before.uuid}, the case ran on {r.device.uuid}"], None
    if not r.samples:
        return ["no samples"], None
    loaded = loaded_samples(r)
    if not loaded:
        return [
            (
                "no GPU clock reading inside the timed samples (raise --steps or --repeats "
                "past the 100 ms nvidia-smi period)"
            )
        ], None
    problems = []
    sm = [s.clocks_sm for s in loaded]
    if max(sm) > (1 + CLOCK_TOLERANCE) * min(sm):
        problems.append(f"SM clock moved {min(sm):.0f}-{max(sm):.0f} MHz under load")
    bad = 0
    for s in loaded:
        bad |= s.event_reasons & ~BENIGN_REASONS
    if bad:
        problems.append("throttle reasons active under load: " + ", ".join(reasons_named(bad)))
    return problems, stats.median(sm)


def ineligibility(a: PerfResult, b: PerfResult) -> list[str]:
    reasons = []
    for tag, r in (("A", a), ("B", b)):
        if r.status != "ok":
            reasons.append(f"{tag}: {r.status}" + (f" ({r.reason})" if r.reason else ""))
        failed = [c.name for c in r.checks if not c.passed]
        if failed and r.status == "ok":
            reasons.append(f"{tag}: checks failed: {', '.join(failed)}")
        if len(r.samples) < MIN_SAMPLES:
            reasons.append(f"{tag}: {len(r.samples)} samples < {MIN_SAMPLES}")
        if r.profiled or r.timing != "off":
            reasons.append(f"{tag}: instrumented run (timing {r.timing}, profiled {r.profiled})")
    if a.case.backend == "cuda":
        if a.device is None or b.device is None:
            reasons.append("CUDA result without a device fingerprint")
        else:
            if a.device.name != b.device.name:
                reasons.append(f"GPU differs: {a.device.name} vs {b.device.name}")
            if a.device.cc != b.device.cc:
                reasons.append(f"compute capability differs: {a.device.cc} vs {b.device.cc}")
            if a.device.cuda_driver // 1000 != b.device.cuda_driver // 1000:
                reasons.append(f"driver major differs: {a.device.cuda_driver} vs {b.device.cuda_driver}")
        clocks = []
        for tag, r in (("A", a), ("B", b)):
            problems, sm = clock_problems(r)
            reasons += [f"{tag}: {p}" for p in problems]
            clocks.append(sm)
        if None not in clocks and max(clocks) > (1 + CLOCK_TOLERANCE) * min(clocks):
            reasons.append(f"SM clock differs between runs: {clocks[0]:.0f} vs {clocks[1]:.0f} MHz")
    for field in ("cuda_prec_mode", "real_storage", "real_work"):
        if getattr(a.build, field) != getattr(b.build, field):
            reasons.append(f"{field} differs: {getattr(a.build, field)} vs {getattr(b.build, field)}")
    return reasons


def verified(r: PerfResult) -> bool:
    return any(c.kind in ("cpu_twin", "oracle") for c in r.checks)


def compare(
    a: PerfResult,
    b: PerfResult,
    *,
    threshold: float | None = None,
    floor_seconds: float | None = None,
    seed: int = SEED,
) -> ComparisonRow:
    if a.key() != b.key():
        raise ValueError(f"cannot pair {a.key()} with {b.key()}")
    t = threshold if threshold is not None else a.case.threshold
    floor = floor_seconds if floor_seconds is not None else a.case.floor_seconds
    row = {
        "case": a.case.id,
        "variant": a.case.variant,
        "backend": a.case.backend,
        "params": a.case.params.model_dump(),
        "threshold": t,
        "floor_seconds": floor,
        "n_a": len(a.samples),
        "n_b": len(b.samples),
        "median_a_s": None,
        "median_b_s": None,
        "ratio": None,
        "ci_low": None,
        "ci_high": None,
        "reason": None,
    }
    problems = ineligibility(a, b)
    if problems:
        return ComparisonRow(**row | {"verdict": "ineligible", "reason": "; ".join(problems)})
    sa, sb = [s.seconds for s in a.samples], [s.seconds for s in b.samples]
    row |= {"median_a_s": stats.median(sa), "median_b_s": stats.median(sb)}
    if not (verified(a) and verified(b)):
        return ComparisonRow(**row | {"verdict": "unverified", "reason": "no cpu_twin or oracle check: raw times only"})
    lo, hi = bootstrap_ratio_ci(sa, sb, seed)
    material = abs(row["median_b_s"] - row["median_a_s"]) > floor
    if lo > 1 + t and material:
        verdict = "regressed"
    elif hi < 1 - t and material:
        verdict = "improved"
    elif 1 - t <= lo and hi <= 1 + t:
        verdict = "unchanged"
    else:
        verdict = "inconclusive"
    return ComparisonRow(
        **row | {"verdict": verdict, "ratio": row["median_b_s"] / row["median_a_s"], "ci_low": lo, "ci_high": hi}
    )


# ──────────────────────────────────────────────────────────────── files ──


def load_results(path: Path) -> list[PerfResult]:
    """A result file, or every *.json result in a directory."""
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    out = []
    for f in files:
        data = json.loads(f.read_text())
        if isinstance(data, dict) and data.get("schema") == RESULT_SCHEMA:
            out.append(PerfResult.model_validate(data))
        elif path.is_file():
            raise ValueError(f"{f}: not an {RESULT_SCHEMA} object")
    if not out:
        raise ValueError(f"{path}: no {RESULT_SCHEMA} results")
    return out


def compare_paths(
    a: Path, b: Path, *, threshold: float | None = None, floor_seconds: float | None = None, seed: int = SEED
) -> PerfComparison:
    left = {r.key(): r for r in load_results(a)}
    right = {r.key(): r for r in load_results(b)}
    common = [k for k in left if k in right]
    if not common:
        raise ValueError("no result in A pairs with one in B (case, variant, backend, params)")
    rows = [compare(left[k], right[k], threshold=threshold, floor_seconds=floor_seconds, seed=seed) for k in common]
    return PerfComparison(a=[str(a)], b=[str(b)], seed=seed, rows=rows)


def comparison_table(c: PerfComparison) -> str:
    lines = [
        "| case | variant | n A/B | median A | median B | ratio [95% CI] | verdict |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    def med(v):
        return f"{v * 1e3:.4f} ms" if v is not None else "-"

    for r in c.rows:
        ratio = f"{r.ratio:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}]" if r.ratio is not None else "-"
        verdict = r.verdict + (f" ({r.reason})" if r.reason else "")
        lines.append(
            f"| {r.case} | {r.variant} | {r.n_a}/{r.n_b} | {med(r.median_a_s)} | "
            f"{med(r.median_b_s)} | {ratio} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def results_table(results: list[PerfResult]) -> str:
    lines = [
        "| case | variant | status | n | median / unit | MAD | checks |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        s = r.statistics
        checks = f"{sum(c.passed for c in r.checks)}/{len(r.checks)}"
        if not verified(r):
            checks += " (unverified)"
        lines.append(
            f"| {r.case.id} | {r.case.variant} | {r.status} | {s.n if s else 0} | "
            + (f"{s.median_per_unit_s * 1e6:.3f} us/{s.unit} | {s.mad_s / s.median_s:.2%} | " if s else "- | - | ")
            + f"{checks} |"
        )
    return "\n".join(lines) + "\n"


# ──────────────────────────────────────────────────────────── execution ──


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def parse_smi_row(line: str, when: float) -> GpuSnapshot:
    cells = [c.strip() for c in line.split(",")]
    if len(cells) != len(SMI_FIELDS):
        raise ValueError(f"unexpected nvidia-smi row: {line!r}")
    v = dict(zip(SMI_FIELDS, cells, strict=True))
    reasons = v["clocks_event_reasons.active"]
    na = ("[N/A]", "N/A", "[Not Supported]", "")
    return GpuSnapshot(
        time=when,
        name=v["name"],
        uuid=v["uuid"],
        compute_cap=None if v["compute_cap"] in na else v["compute_cap"],
        clocks_sm=_float(v["clocks.sm"]),
        clocks_max_sm=_float(v["clocks.max.sm"]),
        clocks_mem=_float(v["clocks.mem"]),
        power_limit=_float(v["power.limit"]),
        persistence_mode=None if v["persistence_mode"] in na else v["persistence_mode"],
        temperature=_float(v["temperature.gpu"]),
        event_reasons=None if reasons in na else int(reasons, 16),
        utilization=_float(v["utilization.gpu"]),
    )


def smi_argv(gpu: str, period_ms: int | None = None) -> list[str]:
    argv = ["nvidia-smi", "-i", gpu, f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits"]
    return argv + ([f"-lms={period_ms}"] if period_ms else [])


def smi_snapshot(gpu: str) -> GpuSnapshot:
    out = subprocess.run(smi_argv(gpu), capture_output=True, text=True, check=True, timeout=30)
    return parse_smi_row(out.stdout.strip().splitlines()[0], time.time())


def physical_gpu(device: int) -> str:
    """The nvidia-smi id of CUDA device @p device under CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return str(device)
    ids = visible.split(",")
    if device >= len(ids):
        raise ValueError(f"--device {device} is not in CUDA_VISIBLE_DEVICES={visible}")
    return ids[device]


class GpuSampler:
    """nvidia-smi rows every @p period_ms while the harness runs."""

    def __init__(self, gpu: str, period_ms: int = 100) -> None:
        self.gpu, self.period_ms = gpu, period_ms

    def __enter__(self) -> Self:
        self.before = smi_snapshot(self.gpu)
        self.log = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen(
            smi_argv(self.gpu, self.period_ms), stdout=self.log, stderr=subprocess.DEVNULL, text=True
        )
        self.start = time.time()
        return self

    def __exit__(self, *exc) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=30)
        end = time.time()
        self.after = smi_snapshot(self.gpu)
        self.log.seek(0)
        rows = [line for line in self.log.read().splitlines() if line.strip()]
        self.log.close()
        step = (end - self.start) / max(len(rows), 1)
        self.during = [parse_smi_row(line, self.start + i * step) for i, line in enumerate(rows)]

    def clocks(self) -> GpuClocks:
        return GpuClocks(before=self.before, after=self.after, during=self.during)


def harness_binary(build_dir: Path | None, binary: Path | None) -> Path:
    path = binary if binary is not None else (build_dir / "bin" / "atv_perf" if build_dir else None)
    if path is None:
        raise ValueError("give --build-dir (its bin/atv_perf) or --binary")
    if not path.is_file():
        raise FileNotFoundError(f"{path}: build the atv_perf target (-DATV_BUILD_BENCHMARKS=ON)")
    return path.resolve()


def list_cases(binary: Path) -> list[dict]:
    out = subprocess.run([str(binary), "list", "--json"], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def harness_env(threads: int) -> dict[str, str]:
    """Pinned BLAS/OpenMP threads; never OMP_PROC_BIND (single-threads OpenBLAS)."""
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_PROC_BIND", "OMP_PLACES")}
    env |= {"OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    return env


def run_harness(
    binary: Path,
    case: str,
    variant: str,
    *,
    size: int | None = None,
    steps: int | None = None,
    repeats: int = 5,
    warmup: int = 1,
    threads: int = 1,
    device: int = 0,
    timing: str = "off",
    artifacts: Path | None = None,
    backend: str = "cuda",
    source: dict | None = None,
    params: tuple[str, ...] = (),
) -> tuple[int, list[PerfResult], str]:
    """One atv_perf process for one case and variant, with GPU observation."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.json"
        argv = [
            str(binary),
            "run",
            "--case",
            case,
            "--variant",
            variant,
            "--repeats",
            str(repeats),
            "--warmup",
            str(warmup),
            "--threads",
            str(threads),
            "--device",
            str(device),
            "--timing",
            timing,
            "--json",
            str(raw),
        ]
        argv += ["--size", str(size)] if size is not None else []
        argv += ["--steps", str(steps)] if steps is not None else []
        argv += ["--artifacts", str(artifacts)] if artifacts is not None else []
        for p in params:
            argv += ["--param", p]
        env = harness_env(threads)
        if backend == "cuda":
            with GpuSampler(physical_gpu(device)) as sampler:
                proc = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
            clocks = sampler.clocks()
        else:
            proc = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
            clocks = None
        if proc.returncode == 2 and not raw.exists():
            raise ValueError(f"atv_perf failed:\n{proc.stdout}{proc.stderr}")
        documents = json.loads(raw.read_text())
    digest = file_hash(binary)
    results = []
    for doc in documents:
        r = PerfResult.model_validate(doc)
        r.binary_sha256 = digest
        r.source = source
        r.gpu_clocks = clocks
        r.environment = {k: env[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        if r.samples:
            r.statistics = summarize(r.samples)
        results.append(r)
    return proc.returncode, results, proc.stdout + proc.stderr


def source_identity(root: Path, manifest: Path | None = None) -> dict:
    """Commit, dirty state and tree digest of the checkout (not the per-file map);
    a transported snapshot is verified against its `manifest` instead of git."""
    info = source_info(root, manifest)
    return {k: info[k] for k in ("commit", "dirty", "diff_sha256", "tree_sha256")}


def result_path(out: Path, r: PerfResult) -> Path:
    return out / f"{r.case.id}--{r.case.variant}.json"


def write_result(out: Path, r: PerfResult) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = result_path(out, r)
    path.write_text(json.dumps(r.dump(), indent=1) + "\n")
    return path


def selected(binary: Path, case: str, variant: str | None) -> list[tuple[dict, str]]:
    """(case description, variant) pairs a perf run executes."""
    jobs = []
    for c in list_cases(binary):
        if not fnmatch.fnmatchcase(c["id"], case):
            continue
        variants = c["variants"] or [""]
        if variant == "all":
            jobs += [(c, v) for v in variants]
        elif variant is None:
            jobs.append((c, variants[0]))
        elif variant in variants:
            jobs.append((c, variant))
    if not jobs:
        raise ValueError(f"no case matches {case!r}" + (f" with variant {variant!r}" if variant else ""))
    return jobs


def perf_run(
    binary: Path,
    case: str,
    variant: str | None,
    out: Path,
    *,
    root: Path,
    source_manifest: Path | None = None,
    **options,
) -> tuple[int, list[PerfResult]]:
    code, results = 0, []
    source = source_identity(root, source_manifest)
    for desc, v in selected(binary, case, variant):
        rc, rs, log = run_harness(
            binary, desc["id"], v, backend=desc["backend"], source=source, artifacts=out / "artifacts", **options
        )
        print(log, end="")
        code = max(code, rc)
        for r in rs:
            write_result(out, r)
            results.append(r)
    (out / "summary.md").write_text(results_table(results))
    return code, results


def merge(rounds: list[PerfResult]) -> PerfResult:
    """Results of one binary over several interleaved rounds as one result:
    samples pooled, every check kept, worst status, clocks of every round."""
    first = rounds[0]
    order = {"ok": 0, "wrong_answer": 1, "error": 2}
    worst = max(rounds, key=lambda r: order[r.status])
    clocks = None
    if all(r.gpu_clocks for r in rounds):
        clocks = GpuClocks(
            before=rounds[0].gpu_clocks.before,
            after=rounds[-1].gpu_clocks.after,
            during=[s for r in rounds for s in r.gpu_clocks.during],
        )
    merged = first.model_copy(deep=True)
    merged.status, merged.reason = worst.status, worst.reason
    merged.samples = [s for r in rounds for s in r.samples]
    merged.checks = [c for r in rounds for c in r.checks]
    merged.gpu_clocks = clocks
    merged.profile = None
    if {r.binary_sha256 for r in rounds} != {first.binary_sha256}:
        raise ValueError("rounds of one side ran different binaries")
    merged.statistics = summarize(merged.samples) if merged.samples else None
    return merged


def perf_ab(
    binary_a: Path,
    binary_b: Path,
    case: str,
    variant: str | None,
    out: Path,
    *,
    rounds: int,
    root: Path,
    threshold: float | None = None,
    floor_seconds: float | None = None,
    source_manifest: Path | None = None,
    **options,
) -> PerfComparison:
    """Interleave A and B (ABBA order) on one device; pool each side's samples."""
    if rounds < 1:
        raise ValueError("--rounds must be positive")
    jobs_a, jobs_b = selected(binary_a, case, variant), selected(binary_b, case, variant)
    if [(c["id"], v) for c, v in jobs_a] != [(c["id"], v) for c, v in jobs_b]:
        raise ValueError("binaries A and B register different cases or variants")
    rows = []
    source = source_identity(root, source_manifest)
    for desc, v in jobs_a:
        sides: dict[str, list[PerfResult]] = {"a": [], "b": []}
        for k in range(rounds):
            for side in ("a", "b") if k % 2 == 0 else ("b", "a"):
                binary = binary_a if side == "a" else binary_b
                _, rs, log = run_harness(binary, desc["id"], v, backend=desc["backend"], source=source, **options)
                print(f"[round {k + 1} {side.upper()}] {log}", end="")
                sides[side] += rs
        a, b = merge(sides["a"]), merge(sides["b"])
        write_result(out / "a", a)
        write_result(out / "b", b)
        rows.append(compare(a, b, threshold=threshold, floor_seconds=floor_seconds))
    comparison = PerfComparison(a=[str(binary_a)], b=[str(binary_b)], seed=SEED, rows=rows)
    write_comparison(out / "comparison.json", comparison)
    return comparison


def write_comparison(path: Path, c: PerfComparison) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(c.model_dump(mode="json", by_alias=True), indent=1) + "\n")
    path.with_suffix(".md").write_text(comparison_table(c))
