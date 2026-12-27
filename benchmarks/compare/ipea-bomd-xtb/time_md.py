"""Alternate public NVE runs with in-process xtb 6.8.0 energy-gradient calls."""

import argparse
import ctypes as ct
import json
import os
import re
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from bomd import DECK, HERE, KAPPA, Trajectory, Z

from tools.tb_oracle.pin_ipea import staged_ipea

BOHR = 1.8897261245650618
HA = 27.211386245988
DT = 0.0001


class Xtb:
    """The explicit-parameter calculator from xtb.h, with cold SCC at each point."""

    def __init__(self, lib, parameters, symbols, r):
        self.lib = lib
        self.env = ct.c_void_p(lib.xtb_newEnvironment())
        self.calc = ct.c_void_p(lib.xtb_newCalculator())
        numbers = np.array([Z[s] for s in symbols], np.int32)
        self.mol = ct.c_void_p(
            lib.xtb_newMolecule(
                self.env,
                ct.byref(ct.c_int(len(r))),
                np.ctypeslib.as_ctypes(numbers),
                np.ctypeslib.as_ctypes(r * BOHR),
                None,
                None,
                None,
                None,
            )
        )
        lib.xtb_loadGFN1xTB(self.env, self.mol, self.calc, os.fsencode(parameters))
        lib.xtb_setAccuracy(self.env, self.calc, ct.c_double(0.01))
        lib.xtb_setMaxIter(self.env, self.calc, 250)
        lib.xtb_setVerbosity(self.env, 0)
        if lib.xtb_checkEnvironment(self.env):
            raise RuntimeError("failed to load IPEA parameters")

    def close(self):
        self.lib.xtb_delCalculator(ct.byref(self.calc))
        self.lib.xtb_delMolecule(ct.byref(self.mol))
        self.lib.xtb_delEnvironment(ct.byref(self.env))

    def evaluate(self, r):
        lib, env = self.lib, self.env
        g = np.empty_like(r)
        e = ct.c_double()
        lib.xtb_updateMolecule(env, self.mol, np.ctypeslib.as_ctypes(r * BOHR), None)
        result = ct.c_void_p(lib.xtb_newResults())
        try:
            lib.xtb_singlepoint(env, self.mol, self.calc, result)
            lib.xtb_getEnergy(env, result, ct.byref(e))
            lib.xtb_getGradient(env, result, np.ctypeslib.as_ctypes(g))
            if lib.xtb_checkEnvironment(env):
                raise RuntimeError("xtb single point failed")
            return e.value * HA, -g * HA * BOHR
        finally:
            lib.xtb_delResults(ct.byref(result))

    def run(self, r, v, kick):
        energy, f = self.evaluate(r)
        for _ in range(DECK["steps"]):
            v = v + kick * f
            r = r + DT * v
            energy, f = self.evaluate(r)
            v = v + kick * f
        return energy, f


def check_endpoint(path, force, energy, reference_force):
    delta = path.frame.meta["energy"] - energy
    errors = force - reference_force
    if not abs(delta) <= 0.05 or not np.all(abs(errors) <= 0.001):
        raise ValueError(f"energy error {delta}, signed force errors {errors}")
    return {"energy_eV": delta, "max_abs_force_eV_A": float(abs(errors).max())}


def benchmark(lib, parameters, waters, output):
    grid = np.arange(waters)
    shifts = 10 + 4 * np.column_stack((grid % 4, (grid // 4) % 4, grid // 16))
    r = (
        shifts[:, None, :] + np.array([[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0.1]])
    ).reshape(-1, 3)
    symbols = ["O", "H", "H"] * waters
    v = np.tile(DECK["velocity_A_ps"][:3], (waters, 1))
    kick = DT * KAPPA / 2 / np.array([DECK["mass_u"][s] for s in symbols])[:, None]
    oracle = Xtb(lib, parameters, symbols, r)
    try:
        path = Trajectory(symbols, r, v, DT)
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "scc"
            lib.xtb_setOutput(oracle.env, os.fsencode(log))
            lib.xtb_setVerbosity(oracle.env, 2)
            energy, force = oracle.run(r, v, kick)
            lib.xtb_releaseOutput(oracle.env)
            lib.xtb_setVerbosity(oracle.env, 0)
            counts = re.findall(
                r"convergence criteria satisfied after\s+(\d+) iterations",
                log.read_text(),
            )
        iterations = []
        for step in range(DECK["steps"] + 1):
            _, _, f = path.advance(int(step > 0))
            iterations.append(path.method.last_scc_iterations())
        check_endpoint(path, f, energy, force)
        report = {
            "xtb": "6.8.0",
            "atoms": len(r),
            "steps": DECK["steps"],
            "dt_ps": DT,
            "threads": os.environ["OMP_NUM_THREADS"],
            "load_before": os.getloadavg(),
            "cpu_iterations": iterations,
            "xtb_iterations": counts,
            "energy_tol_Eh": 1e-8,
            "cpu_max_shell_e": path.method.scc_tol,
            "xtb_rms_e": 2e-7,
            "speed_comparison_eligible": False,
            "reason": "xtb 6.8.0 cannot select a maximum shell charge residual",
            "endpoint_errors": [],
            "cpu_s": [],
            "xtb_s": [],
        }
        for _ in range(5):
            path = Trajectory(symbols, r, v, DT)
            start = perf_counter()
            path.md.run(path.frame, DECK["steps"])
            cpu_s = perf_counter() - start
            _, _, f = path.state()
            start = perf_counter()
            energy, force = oracle.run(r, v, kick)
            xtb_s = perf_counter() - start
            report["endpoint_errors"].append(check_endpoint(path, f, energy, force))
            report["cpu_s"].append(cpu_s)
            report["xtb_s"].append(xtb_s)
        report["load_after"] = os.getloadavg()
        print(json.dumps(report, allow_nan=False), file=output, flush=True)
    finally:
        oracle.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="xtb 6.8.0 installation")
    parser.add_argument("--waters", type=int, nargs="+", default=[16, 32, 64])
    args = parser.parse_args()
    output = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    lib = ct.CDLL(str(args.prefix / "lib/libxtb.so.6.8.0"))
    for kind in ("Environment", "Calculator", "Molecule", "Results"):
        getattr(lib, "xtb_new" + kind).restype = ct.c_void_p
    parameters = (args.prefix / "share/xtb/param_ipea-xtb.txt").resolve()
    with staged_ipea(parameters):
        for line in (HERE / "xtb-6.8.0.jsonl").read_text().splitlines():
            pin = json.loads(line)
            if "gradient_Eh_bohr" not in pin:
                continue
            rows = [line.split() for line in pin["xyz_angstrom"]]
            r = np.array([row[1:] for row in rows], float)
            api = Xtb(lib, parameters, [row[0] for row in rows], r)
            try:
                energy, force = api.evaluate(r)
                np.testing.assert_allclose(
                    energy, pin["TOTAL ENERGY_Eh"] * HA, atol=1e-8, rtol=0
                )
                np.testing.assert_allclose(force, pin["forces_eV_A"], atol=1e-7, rtol=0)
            finally:
                api.close()
        for waters in args.waters:
            benchmark(lib, parameters, waters, output)
