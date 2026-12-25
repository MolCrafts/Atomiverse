"""Run public AM1 against the unrestricted and restricted OpenMOPAC pins."""
import argparse
import json
from pathlib import Path
import sys

import atomiverse as av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_nddo_checks import Z, check_pin, frame_for, near

ARCHIVE = Path(__file__).resolve().parents[3] / "tools/tb_oracle/inputs/mopac"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    for archive in ("uhf-23.2.5", "live-23.2.5"):
        for name, pin in json.loads((ARCHIVE / archive / "pins.json").read_text()).items():
            if pin["method"] != "AM1":
                continue
            mult = 1
            if "alpha" in pin:
                assert (pin["alpha"], pin["beta"]) == (4, 2 if name == "ch2" else 3)
                mult = 1 + pin["alpha"] - pin["beta"]
            frame = frame_for(pin)
            method = av.AM1(multiplicity=mult, device=args.device, max_iter=1000,
                            density_tol=1e-10, energy_tol=1e-12)
            method.run(frame)
            check_pin(method, frame, pin, force=False)
            assert method.has_density()
            for attempt in range(2):
                if attempt:
                    method = av.AM1(multiplicity=mult, device=args.device, max_iter=1,
                                    density_tol=1e-10, energy_tol=1e-12)
                    try:
                        method.forces(frame)
                    except RuntimeError as error:
                        assert "did not converge" in str(error)
                        assert not method.last_result().converged
                    else:
                        raise AssertionError("One SCF iteration unexpectedly converged")
                    method.max_iter = 1000
                forces = method.forces(frame)
                check_pin(method, frame, pin)
                near(forces, pin["forces_ev_angstrom"], 1e-5)
                result = method.last_result()
                if mult > 1:
                    core = np.array([1 if e == "H" else Z[e] - 2 for e in pin["elements"]])
                    near(core - result.mulliken_charges, pin["populations_e"], 1e-7)
                print(json.dumps(dict(case=name, device=args.device, retry=bool(attempt),
                                      oracle=pin["oracle_version"], energy_ev=result.total_energy_ev,
                                      heat=result.heat_of_formation_kcal_mol,
                                      charges=list(result.mulliken_charges), forces=forces.tolist())))


if __name__ == "__main__":
    main()
