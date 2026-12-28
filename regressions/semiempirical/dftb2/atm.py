"""Check public DFTB2 D3(BJ) and ATM against paired DFTB+ 26.1 solves."""

import hashlib
import json

import atomiverse as av
import molpy
import numpy as np
from dftb2_k import HERE, INPUTS, method

DECK = INPUTS / "dftb2-atm"


def main():
    for line in (HERE / "atm.jsonl").read_text().splitlines():
        pin = json.loads(line)
        path = DECK / pin["geometry"]
        for source in (path, DECK / "atm.hsd"):
            assert (
                hashlib.sha256(source.read_bytes()).hexdigest()
                == pin["sha256"][source.name]
            )
        n, kind = path.read_text().splitlines()[0].split()
        data = np.loadtxt(path, skiprows=2, max_rows=int(n))
        periodic = kind == "S"
        z = np.where(data[:, 1] == 1, 8, 1).astype(np.uint32)
        xyz = data[:, 2:]
        lengths = (
            np.loadtxt(path, skiprows=int(n) + 3).diagonal()
            if periodic
            else np.full(3, 30.0)
        )
        results = {}
        for flag in ("off", "No", "Yes"):
            frame = molpy.Frame(
                {"atoms": {"atomic_number": z, **dict(zip("xyz", xyz.T.copy()))}}
            )
            frame.box = molpy.Box.ortho(lengths.tolist())
            frame.meta["units_style"] = "metal"
            d = method()
            d.k_mesh = (1, 1, 1)
            if not periodic:
                d.boundary = av.DftbBoundary.cluster
            d.d3_periodic = periodic
            d.d3 = flag != "off"
            d.d3_atm = flag == "Yes"
            if pin["cutoff_bohr"] == 40:
                d.d3_cutoff = 40 * pin["angstrom_per_bohr"]
            av.Evaluate(units="metal").set_evaluator(d).run(frame)
            forces = np.column_stack(
                [frame["atoms"][key] for key in ("fx", "fy", "fz")]
            )
            values = dict(
                energy=d.last_energy(),
                dispersion=d.last_e_disp(),
                forces=forces.ravel(),
            )
            assert 0 <= d.last_scc_residual() <= 1e-11
            if periodic:
                values["stress"] = np.asarray(d.last_stress())[
                    [[0, 3, 4], [3, 1, 5], [4, 5, 2]]
                ].ravel()
            results[flag] = values
            if flag == "off":
                assert values["dispersion"] == 0
                continue
            np.testing.assert_allclose(
                values["energy"] - results["off"]["energy"],
                values["dispersion"],
                atol=1e-8,
                rtol=0,
            )
            frame.meta["units_style"] = "electronic"
            np.testing.assert_allclose(d.forces(frame), forces, atol=1e-10, rtol=0)
            if periodic:
                np.testing.assert_allclose(
                    d.stress(frame),
                    values["stress"][[0, 4, 8, 1, 2, 5]],
                    atol=1e-10,
                    rtol=0,
                )
        if periodic:
            # Differentiate the isolated ATM contribution under xx strain.
            # The nearest water image crosses the cutoff at 9.85e-7 strain.
            step = 2e-7
            energies = []
            for stretch in (1 - step, 1 + step):
                scaled = xyz.copy()
                scaled[:, 0] *= stretch
                frame = molpy.Frame(
                    {"atoms": {"atomic_number": z, **dict(zip("xyz", scaled.T.copy()))}}
                )
                frame.box = molpy.Box.ortho((lengths * [stretch, 1, 1]).tolist())
                frame.meta["units_style"] = "electronic"
                d.d3_atm = True
                d.run(frame)
                combined = d.last_e_disp()
                d.d3_atm = False
                d.run(frame)
                energies.append(combined - d.last_e_disp())
            stress_xx = (energies[0] - energies[1]) / (2 * step * np.prod(lengths))
            np.testing.assert_allclose(
                stress_xx,
                results["Yes"]["stress"][0] - results["No"]["stress"][0],
                atol=1e-8,
                rtol=0,
            )
        results["difference"] = {
            k: v - results["No"][k] for k, v in results["Yes"].items()
        }
        for flag in ("No", "Yes", "difference"):
            diff = flag == "difference"
            limits = dict(
                energy=1e-6,
                dispersion=1e-6,
                forces=1e-6 if diff else 1e-5,
                stress=1e-8 if diff else 1e-5,
            )
            errors = {
                key: float(np.max(abs(value - np.array(pin[flag][key]))))
                for key, value in results[flag].items()
            }
            print(
                json.dumps(
                    dict(
                        program=pin["program"],
                        case=path.name,
                        cutoff=pin["cutoff_bohr"],
                        atm=flag,
                        errors=errors,
                    ),
                    allow_nan=False,
                )
            )
            assert all(err <= limits[key] for key, err in errors.items()), errors


if __name__ == "__main__":
    main()
