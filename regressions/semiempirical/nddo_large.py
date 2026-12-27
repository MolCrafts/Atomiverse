"""Check public NDDO calls above the CUDA batched solver's capture limit."""

import atomiverse as av
import numpy as np

from benchmarks.perf.semiempirical.nddo_forces.run import CONTROLS, METHODS, make_frame


def compare(name, operation):
    values = []
    for device in ("cpu", "cuda"):
        frame, xyz = make_frame(128)
        method = getattr(av, name)(device=device, **CONTROLS)
        getattr(method, operation)(frame)
        result = method.last_result()
        print(name, operation, device, result.iterations, result.total_energy_ev, flush=True)
        if not result.converged or not 1 <= result.iterations <= CONTROLS["max_iter"]:
            raise AssertionError(f"{name}.{operation} failed on {device}")
        forces = np.asarray(result.forces_ev_a)
        expected = xyz.size if operation == "forces" else 0
        if forces.size != expected:
            raise AssertionError(f"expected {expected} force components, got {forces.size}")
        values.append(np.append(result.total_energy_ev, forces))

    cpu, cuda = values
    np.testing.assert_allclose(cuda, cpu, rtol=1e-9, atol=0, equal_nan=False)


if __name__ == "__main__":
    for model in METHODS:
        for call in ("run", "forces"):
            compare(model, call)
