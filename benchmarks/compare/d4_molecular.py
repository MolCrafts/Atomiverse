"""Time separate energy and force calls on the scf.d4-cpu water chain.

Run with --oracle /path/to/libdftd4.so on CPU, --cuda for paired device
timings, or --cuda-only for profiling. Set OMP_NUM_THREADS and BLAS threads
before launching. One sample sums the two calls, excluding model creation.
"""

import argparse
import ctypes as ct
import json
import os
import time
from contextlib import ExitStack

import molpy
import numpy as np

import atomiverse as av


def oracle_calls(stack, library, numbers, xyz, s9):
    """Use the dftd4 4.x C API with a persistent model and explicit PBE BJ parameters."""
    lib = ct.CDLL(library)
    version = lib.dftd4_get_version()
    if version != 40301:
        raise RuntimeError(f"Expected dftd4 4.3.1, got {version}")
    ptr = ct.c_void_p

    def handle(name, constructor, *args):
        constructor.restype = ptr
        obj = ptr(constructor(*args))
        if not obj:
            raise RuntimeError(f"dftd4 failed to construct {name}")
        stack.callback(getattr(lib, "dftd4_delete_" + name), ct.byref(obj))
        return obj

    error = handle("error", lib.dftd4_new_error)
    positions = xyz * 1.8897261245650618  # Å to Bohr
    mol = handle(
        "structure",
        lib.dftd4_new_structure,
        error,
        len(numbers),
        ptr(numbers.ctypes.data),
        ptr(positions.ctypes.data),
        None,
        None,
        None,
    )
    model = handle("model", lib.dftd4_new_d4_model, error, mol)
    param = handle(
        "param",
        lib.dftd4_new_rational_damping,
        error,
        *map(ct.c_double, (1, 0.95948085, s9, 0.38574991, 4.80688534, 16)),
    )
    energy = ct.c_double()
    gradient = np.empty_like(xyz)
    sigma = np.empty((3, 3))
    args = error, mol, model, param, ct.byref(energy)
    lib.dftd4_get_dispersion.restype = None

    def evaluate():
        lib.dftd4_get_dispersion(*args, None, None)
        value = energy.value
        lib.dftd4_get_dispersion(
            *args, ptr(gradient.ctypes.data), ptr(sigma.ctypes.data)
        )
        if lib.dftd4_check_error(error):
            raise RuntimeError("dftd4 dispersion failed")
        return value, -gradient

    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waters", type=int, default=512)
    parser.add_argument("--runs", type=int, default=5)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--oracle")
    mode.add_argument("--cuda", action="store_true")
    mode.add_argument("--cuda-only", action="store_true")
    args = parser.parse_args()
    numbers = np.tile(np.array([8, 1, 1], dtype=np.int32), args.waters)
    xyz = np.column_stack(
        (
            4.0 * np.repeat(np.arange(args.waters), 3),
            np.tile([0, 0.7572, -0.7572], args.waters),
            np.tile([0.1173, -0.4692, -0.4692], args.waters),
        )
    )
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", numbers.astype(np.uint32))
    for k, axis in enumerate("xyz"):
        atoms.insert(axis, xyz[:, k].copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(max(40, 4 * args.waters + 20))
    for s9 in (0, 1):
        with ExitStack() as stack:
            calls = {}
            if not args.cuda_only:
                cpu = av.D4(s9=s9)
                calls["cpu"] = lambda: (cpu.energy(frame), cpu.forces(frame))
            if args.oracle:
                calls["dftd4-4.3.1"] = oracle_calls(
                    stack, args.oracle, numbers, xyz, s9
                )
            else:
                gpu = av.CudaD4(s9=s9)
                calls["cuda"] = lambda: (gpu.energy(frame), gpu.forces(frame))
            for run in range(args.runs + 1):
                for name, call in calls.items():
                    start = time.perf_counter()
                    energy, forces = call()
                    seconds = time.perf_counter() - start
                    print(
                        json.dumps(
                            dict(
                                engine=name,
                                atomiverse=av.__version__,
                                atoms=len(numbers),
                                s9=s9,
                                run=run,
                                threads=os.getenv("OMP_NUM_THREADS"),
                                load=os.getloadavg()[0],
                                seconds=seconds,
                                energy=energy,
                                max_force=np.max(np.abs(forces)),
                            ),
                            allow_nan=False,
                        ),
                        flush=True,
                    )
                    if name == "cpu":
                        reference = energy, forces
                    elif not args.cuda_only:
                        np.testing.assert_allclose(
                            energy, reference[0], atol=1e-6, rtol=0
                        )
                        np.testing.assert_allclose(
                            forces, reference[1], atol=1e-7, rtol=0
                        )


if __name__ == "__main__":
    main()
