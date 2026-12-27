"""Serial verification of the archived harmonic and PME public MD workloads."""

import argparse
import json
import math
import os
import re
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import harmonic_bulk

HERE = Path(__file__).resolve().parent
PRODUCT = "afbab02fff90b2231695d11f085b45186a1f9edc"
REST = {"zero": [0, 0], "mixed": [0, 1.2], "positive": [1.2, 1.2]}
MESH = {"cpu": 144, "overlay": 360, "native": 360}
THREADS = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "MKL_NUM_THREADS"),
    "1",
)
RESERVE = 15


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def schedule(workload):
    if workload == "pme":
        return [("pme", rep, engine, 5) for rep in range(6) for engine in MESH]
    return [
        (case, rep, engine, 40)
        for case in harmonic_bulk.REST
        for rep in range(1, 6)
        for engine in ("cpu", "oracle")
    ]


def settings(case, engine):
    common = {"n": 46656, "threads": 1, "units": "lj", "integrator": "nve"}
    if case == "pme":
        return dict(
            common,
            seed=49871,
            side=39,
            alpha=0.48,
            cutoff=12,
            skin=0.5,
            dt=0.0001,
            mesh=MESH[engine],
            order=12 if engine == "cpu" else 7,
            thermo=1,
            dielectric=12.5663706 / (4 * math.pi) if engine == "overlay" else 1,
        )
    return dict(
        common,
        seed=424,
        density=0.84,
        bonds=45360,
        r0=REST[case],
        k=3,
        cutoff=2.5,
        skin=0.3,
        dt=0.001,
        shift=True,
        s12=0,
        warm_steps=3,
    )


def validate(plan, rows):
    last = 0
    for (case, rep, engine, steps), r in zip(plan, rows, strict=True):
        if (r["case"], r["rep"], r["engine"], r["steps"]) != (case, rep, engine, steps):
            raise ValueError("unexpected trial")
        if (
            r["settings"] != settings(case, engine)
            or r["exit"] != 0
            or (engine != "cpu" and r["version"] != 20250722)
        ):
            raise ValueError("settings, exit or version")
        if not (last <= r["start"] < r["end"] < math.inf):
            raise ValueError("overlap or invalid interval")
        last = r["end"]
        if not (0 < r["seconds"] <= last - r["start"]) or not math.isfinite(r["pe"]):
            raise ValueError("invalid timing or energy")
        if case != "pme" and (
            not math.isfinite(r["ebond"]) or not 0 < r["warm"] < math.inf
        ):
            raise ValueError("invalid bond or warmup")


def budget(rows, pending, remaining):
    # Keep process startup, imports, setup and teardown at their full cost.
    projected = RESERVE
    for _, _, engine, steps in pending:
        projected += max(
            (
                r["end"] - r["start"] + r["seconds"] * (steps / r["steps"] - 1)
                for r in rows
                if r["engine"] == engine
            ),
            default=0,
        )
    if not math.isfinite(remaining) or projected >= remaining:
        raise ValueError(
            f"budget: projected_s={projected:.3f} remaining_s={remaining:.3f}"
        )


def child(argv, env, cwd, deadline):
    start = time.monotonic()
    budget([], [], deadline - start)
    with tempfile.TemporaryFile(dir=cwd) as out:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdout=out, stderr=out, start_new_session=True
        )
        try:
            status = proc.wait(timeout=deadline - time.monotonic() - RESERVE)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        end = time.monotonic()
        if status:
            out.seek(max(0, out.tell() - 65536))
            tail = out.read().decode(errors="replace")[-2000:]
            raise ValueError(f"exit {status}: {tail}")
        out.seek(0)
        records = [json.loads(line) for line in out if line.startswith(b"{")]
    return {
        "pid": proc.pid,
        "start": start,
        "end": end,
        "wall_s": end - start,
        "exit": status,
    }, records


def check_prerequisites(stage, records):
    if stage == "generate":
        expected = [
            {"api": api, "end": end, "r0": r0, "lammps": 20250722}
            for r0 in (0, 1.2)
            for end in ("4 4 4", "4.75 4.5 4.25")
            for api in ("Evaluate", "MD")
        ]
    else:
        expected = []
        for case in ("ortho", "tilted", "dimer"):
            expected.extend({"case": case, "kmax": k} for k in (12, 16))
            expected.extend(
                {"case": case, "driver": api, "spacing": spacing, "order": order}
                for api in ("Evaluate", "MD")
                for spacing, order in ((0.75, 6), (0.25, 10), (0.18, 12))
            )
        meshes = [("ewald", 12), ("ewald-cutoff", 16)]
        meshes.extend(
            (method, size)
            for method, mesh in MESH.items()
            for size in (mesh, mesh * 5 // 4)
        )
        expected.extend(
            {"method": method, "mesh": size, "n": 46656, "lammps": 20250722}
            for method, size in meshes
        )
    if len(records) != len(expected):
        raise ValueError(
            f"{stage} prerequisites: expected {len(expected)}, got {len(records)}"
        )
    for record, identity in zip(records, expected, strict=True):
        if not identity.items() <= record.items():
            raise ValueError(f"{stage} prerequisites: expected {identity}")
        if stage == "generate":
            values = record["got"]
            if len(values) != 14:
                raise ValueError("incomplete dimer prerequisites")
        elif "kmax" in identity:
            values = [record["change"]]
        else:
            values = [record[k] for k in ("energy", "force", "virial")]
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite prerequisites")


def origin(module, root):
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError(f"stale import: {module.__file__}")


def worker(product, case, engine, steps):
    if any(os.environ.get(k) != v for k, v in THREADS.items()):
        raise ValueError("thread settings")
    if engine != "oracle":
        import atomiverse
        import molpy
        from atomiverse._binding import _cpp

        src, deps, *_ = os.environ["PYTHONPATH"].split(os.pathsep)
        origin(atomiverse, src)
        origin(_cpp, src)
        origin(molpy, deps)
    if case != "pme":
        if engine == "generate":
            dimers(product)
        harmonic_bulk.run(engine, case, steps)
        return
    sys.path.insert(0, str(product / "benchmarks/compare/pme-proof"))
    import run as p

    if (p.STEPS, p.ALPHA, p.RC, p.REF_RC, p.SKIN, p.DT, p.SIDE, len(p.q)) != (
        5,
        0.48,
        12,
        14,
        0.5,
        0.0001,
        39,
        46656,
    ):
        raise ValueError("PME input changed")
    if engine == "cpu":
        loop, values = p.cpu(MESH[engine], steps)
        version = atomiverse.__version__
    else:
        log = Path("lammps.log")
        with p.lammps(cmdargs=["-log", str(log), "-screen", "none"]) as sim:
            version = sim.version()
            if version != 20250722 or sim.extract_setting("world_size") != 1:
                raise ValueError("LAMMPS version/ranks")
            if engine == "qualify":
                runpy.run_path(
                    str(product / "regressions/longrange/ewald-pme/replay.py"),
                    run_name="__main__",
                )
                ref = p.reference(sim, "ewald", 16, 0, p.REF_RC)
                if (
                    p.compare(
                        "ewald", 12, p.reference(sim, "ewald", 12, 0, p.REF_RC), ref
                    )
                    > 1e-12
                ):
                    raise ValueError("Ewald convergence")
                if (
                    p.compare("ewald-cutoff", 16, p.reference(sim, "ewald", 16, 0), ref)
                    > 1e-8
                ):
                    raise ValueError("cutoff convergence")
                for method, mesh in MESH.items():
                    for size in (mesh, mesh * 5 // 4):
                        values = (
                            p.cpu(size, 0)[1]
                            if method == "cpu"
                            else p.reference(sim, method, size, 0)
                        )
                        if (
                            p.compare(method, size, values, ref) > 1e-8
                            and method != "native"
                        ):
                            raise ValueError(f"{method} mesh {size}")
                return
            values = p.reference(sim, engine, MESH[engine], steps)
            sim.command("log none")
            loop, count = re.findall(
                r"Loop time of (\S+) on 1 procs for (\d+) steps", log.read_text()
            )[-1]
            if int(count) != steps or sim.get_thermo("step") != steps:
                raise ValueError("incomplete PPPM")
    p.report(
        case=case,
        backend=engine,
        version=version,
        steps=steps,
        t_s=float(loop),
        pe=values[0],
    )


def dimers(product):
    import molpy
    import numpy as np
    from atomiverse import Evaluate
    from atomiverse.md import MD
    from atomiverse.md.integrator import VelocityVerlet
    from atomiverse.neighbor import NeighborList
    from atomiverse.potentials import bond

    path = (
        product
        / "regressions/forcefield/bond-harmonic-coincident-zero-rest/REFERENCE.md"
    )
    pins = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith('{"lammps"')
    ]
    if len(pins) != 4:
        raise ValueError("missing dimer pins")
    for pin in pins:
        for driver in (Evaluate, MD):
            frame = molpy.Frame()
            frame.meta["units_style"] = "lj"
            frame.box = molpy.Box.cube(12.0)
            a = molpy.Block()
            for axis, x in zip("xyz", map(float, pin["end"].split()), strict=True):
                a.insert(axis, np.array([4.0, x]))
            a.insert("tag", np.arange(2, dtype=np.int32))
            a.insert("mass", np.ones(2))
            a.insert("type_id", np.ones(2, dtype=np.uint64))
            a.insert("atomic_number", np.full(2, 6, dtype=np.uint64))
            frame["atoms"] = a
            b = molpy.Block()
            for key, v in zip(("atomi", "atomj", "type_id"), (0, 1, 1), strict=True):
                b.insert(key, np.array([v], dtype=np.uint64))
            frame["bonds"] = b
            d = driver(units="lj")
            d.set_evaluator(bond.Harmonic([0, 3], [0, pin["r0"]]))
            if driver is MD:
                d.set_integrator(VelocityVerlet(1e-5))
                d.set_neighbor(NeighborList(3, 0.3))
                d.run(frame, 0)
            else:
                d.run(frame)
            a = frame["atoms"]
            forces = np.column_stack([a["f" + k] for k in "xyz"])[np.argsort(a["tag"])]
            got = [
                frame.meta["energy"],
                *forces.ravel(),
                *frame.meta["stress"],
                frame.meta["energy_bond"],
            ]
            np.testing.assert_allclose(
                got, pin["values"] + pin["values"][:1], rtol=1e-8, atol=0
            )
            emit(
                api=driver.__name__,
                r0=pin["r0"],
                end=pin["end"],
                got=got,
                lammps=pin["lammps"],
            )


def replay(args, work):
    product = args.product.resolve()
    deadline = args.deadline
    build = args.build.resolve()
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    for key in ("STORAGE", "WORK"):
        if f"ATV_REAL_{key}:STRING=double" not in cache:
            raise ValueError("expected FP64")
    source = next(
        line.split("=", 1)[1]
        for line in cache
        if line.startswith("CMAKE_HOME_DIRECTORY:")
    )
    if (
        Path(source).resolve() != product
        or (build / "paired.sha").read_text().strip() != PRODUCT
    ):
        raise ValueError("stale product build")
    src = work / "python/src"
    shutil.copytree(product / "python", src.parent)
    (extension,) = build.glob("_atomiverse*.so")
    shutil.copy2(extension, src / "atomiverse")
    deps = args.root.resolve() / ".tack/deps"
    lmp = deps.parent / "oracles/lammps"
    plan = schedule(args.workload)
    rows = []
    first_case = plan[0][0]
    prep = "qualify" if first_case == "pme" else "generate"
    for index, (case, rep, engine, steps) in enumerate(
        [(first_case, -1, prep, 0), *plan]
    ):
        budget(rows, plan[len(rows) :], deadline - time.monotonic())
        env = dict(
            os.environ, **THREADS, PYTHONPATH=f"{src}:{deps}/python", TMPDIR=str(work)
        )
        python = sys.executable
        if engine == "oracle":
            python = lmp / "bin/python"
            del env["PYTHONPATH"]
            env["LD_LIBRARY_PATH"] = f"{lmp}/lib:" + env.get("LD_LIBRARY_PATH", "")
        elif case == "pme":
            env["PYTHONPATH"] += f":{lmp}/lib/python3.12/site-packages"
            if engine != "cpu":
                env["LD_LIBRARY_PATH"] = f"{lmp}/lib:" + env.get("LD_LIBRARY_PATH", "")
        interval, records = child(
            [python, "-B", "-s", __file__, "worker", product, case, engine, str(steps)],
            env,
            work,
            deadline,
        )
        if index == 0:
            check_prerequisites(prep, records)
            emit(stage=prep, checks=records, **interval)
            continue
        (result,) = records
        if case == "pme":
            config = settings(case, engine)
            if result["n"] != config["n"]:
                raise ValueError("input mismatch")
        else:
            config = result["settings"]
        row = dict(
            interval,
            rep=rep,
            settings=config,
            case=result["case"],
            engine=result["backend"],
            version=result["version"],
            steps=result["steps"],
            seconds=result["t_s"],
            pe=result["pe"],
        )
        if case != "pme":
            row.update(warm=result["warm"], ebond=result["ebond"])
        rows.append(row)
        emit(**row)
        validate(plan[:index], rows)
    validate(plan, rows)
    budget(rows, [], deadline - time.monotonic())
    for case in dict.fromkeys(x[0] for x in plan):
        measured = [r for r in rows if r["case"] == case and r["rep"]]
        cpu = min(r["seconds"] for r in measured if r["engine"] == "cpu")
        oracle = min(
            r["seconds"] for r in measured if r["engine"] in ("oracle", "overlay")
        )
        speed = (
            f"{oracle / cpu:.2f}x faster than"
            if cpu <= oracle
            else f"{cpu / oracle:.2f}x slower than"
        )
        emit(
            case=case,
            n=46656,
            pairs=5,
            t_s=cpu,
            t_oracle_s=oracle,
            speed=speed + " LAMMPS",
        )


def main():
    if sys.argv[1:2] == ["worker"]:
        worker(Path(sys.argv[2]), *sys.argv[3:5], int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("pme", "harmonic"))
    for key in ("root", "product", "build"):
        parser.add_argument(key, type=Path)
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    try:
        budget([], [], args.deadline - time.monotonic())
        revisions = []
        for folder in (args.product, HERE):
            for command in (["rev-parse", "HEAD"], ["status", "--porcelain"]):
                value = subprocess.check_output(
                    ["git", *command],
                    cwd=folder,
                    text=True,
                    timeout=args.deadline - time.monotonic() - RESERVE,
                ).strip()
                if command[0] == "rev-parse":
                    revisions.append(value)
                elif value:
                    raise ValueError(f"dirty source {folder}")
        if revisions[0] != PRODUCT:
            raise ValueError("wrong product revision")
        emit(
            stage="start",
            host=socket.gethostname(),
            product=PRODUCT,
            verifier=revisions[1],
            load=os.getloadavg(),
        )
        with tempfile.TemporaryDirectory(dir=args.build.parent) as tmp:
            replay(args, Path(tmp))
        emit(stage="done", load=os.getloadavg())
    except Exception as exc:  # noqa: BLE001 - CLI records every rejection before exiting
        emit(
            stage="rejected",
            reason=f"{type(exc).__name__}: {exc}",
            load=os.getloadavg(),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
