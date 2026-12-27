"""Serialize native xtb GFN1 C API results (xtb.h, API 2)."""

import argparse
import ctypes as c
import json
import math
import re
import subprocess
from pathlib import Path


def pin(lib, path, temp, args):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    z, xyz = [], []
    for line in lines[2:]:
        atom, x, y, zz = line.split()
        z.append({"H": 1, "C": 6, "N": 7, "O": 8}[atom])
        xyz.extend(map(float, (x, y, zz)))
    if len(z) != n:
        raise ValueError(path)

    ptr, integer, real = c.c_void_p, c.c_int, c.c_double
    handles = {}
    lib.xtb_newEnvironment.restype = ptr
    env = ptr(lib.xtb_newEnvironment())
    if not env:
        raise RuntimeError("xtb_newEnvironment")
    handles["Environment"] = env

    def call(name, *values):
        func = getattr(lib, "xtb_" + name)
        new = name.startswith("new")
        func.restype = ptr if new else None
        result = func(*values)
        if lib.xtb_checkEnvironment(env) or (new and not result):
            lib.xtb_showEnvironment(env, None)
            raise RuntimeError((path, temp, name))
        if new:
            handles[name[3:]] = ptr(result)
            return handles[name[3:]]

    try:
        mol = call(
            "newMolecule",
            env,
            c.byref(integer(n)),
            (integer * n)(*z),
            (real * (3 * n))(*(a * 1.8897261245650618 for a in xyz)),
            c.byref(real(args.charge)),
            c.byref(integer(args.uhf)),
            None,
            None,
        )
        calc = call("newCalculator")
        res = call("newResults")
        call("loadGFN1xTB", env, mol, calc, None)
        call("setAccuracy", env, calc, real(args.accuracy))
        call("setMaxIter", env, calc, integer(args.max_iter))
        call("setElectronicTemp", env, calc, real(temp))
        call("singlepoint", env, mol, calc, res)
        nao = integer()
        call("getNao", env, res, c.byref(nao))
        if nao.value <= 0:
            raise RuntimeError("missing orbitals")

        def read(name, size):
            data = (real * size)(*[math.nan] * size)
            call("get" + name, env, res, data)
            if not all(map(math.isfinite, data)):
                raise RuntimeError(name)
            return list(data)

        occ = read("OrbitalOccupations", nao.value)
        electrons = sum(a if a == 1 else a - 2 for a in z) - args.charge
        if abs(sum(occ) - electrons) > 1e-9:
            raise RuntimeError((path, temp, sum(occ), electrons))
        return {
            "case": path.stem,
            "Z": z,
            "xyz_A": xyz,
            "temperature_K": temp,
            "charge": args.charge,
            "uhf": args.uhf,
            "accuracy": args.accuracy,
            "max_iter": args.max_iter,
            "occupations": occ,
            "charges": read("Charges", n),
            "eigenvalues_Eh": read("OrbitalEigenvalues", nao.value),
            "free_energy_Eh": read("Energy", 1)[0],
            "gradient_Eh_bohr": read("Gradient", 3 * n),
        }
    finally:
        for kind, handle in reversed(handles.items()):
            delete = getattr(lib, "xtb_del" + kind)
            delete.restype = None
            delete(c.byref(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "inputs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--temperatures-k", nargs="+", type=float, required=True)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--uhf", type=int, default=0)
    parser.add_argument("--accuracy", type=float, default=1e-4)
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()
    version = subprocess.check_output(["xtb", "--version"], text=True)
    lib = c.CDLL(str(args.library))
    source = {
        "program": re.search(r"xtb version \S+ \(\w+\)", version)[0],
        "api": lib.xtb_getAPIVersion(),
        "library": args.library.resolve().name,
    }
    rows = [
        pin(lib, path, t, args)
        for path in sorted(args.inputs.glob("*.xyz"))
        for t in args.temperatures_k
    ]
    if not rows:
        raise ValueError("no decks")
    args.output.write_text(
        "".join(json.dumps(source | row, allow_nan=False) + "\n" for row in rows)
    )


if __name__ == "__main__":
    main()
