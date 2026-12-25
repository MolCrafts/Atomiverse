"""Pin fixed-coordinate endpoint energies with OpenMM Reference."""

import argparse
import json
import math
from pathlib import Path

import openmm as mm
from openmm import unit
from scipy.special import roots_genlaguerre


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", choices=["Reference"], default="Reference")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    platform = mm.Platform.getPlatformByName(args.platform)
    kcal = unit.kilocalories_per_mole
    temperature = data["temperature"]
    kt = (unit.MOLAR_GAS_CONSTANT_R * temperature * unit.kelvin).value_in_unit(kcal)
    ka, kb = data["K_kcal_mol_A2"]

    def emit(order, index, source, r, weight):
        if not 0 < r < data["box_angstrom"] / 2:
            raise ValueError("distance outside minimum image")
        energies = []
        for context in contexts:
            context.setPositions([(0, 0, 0), (r, 0, 0)] * unit.angstrom)
            state = context.getState(energy=True)
            energies.append(state.getPotentialEnergy().value_in_unit(kcal))
        a, b = energies
        forward = source == "A"
        print(
            json.dumps(
                {
                    "openmm": mm.version.version,
                    "platform": platform.getName(),
                    "units_style": "real",
                    "temperature": temperature,
                    "thermal_energy": kt,
                    "endpoint_a": "A",
                    "endpoint_b": "B",
                    "source": source,
                    "direction": "forward" if forward else "reverse",
                    "snapshot_id": f"{order}-{source}-{index}",
                    "order": order,
                    "weight": weight,
                    "distance": r,
                    "energy_a": a,
                    "energy_b": b,
                    "work": (b - a if forward else a - b) / kt,
                },
                allow_nan=False,
            )
        )

    for equal in (False, True):
        contexts = []
        for k in (ka, ka if equal else kb):
            system = mm.System()
            system.addParticle(1)
            system.addParticle(1)
            force = mm.HarmonicBondForce()
            force.addBond(0, 1, 0, 2 * k * kcal / unit.angstrom**2)
            system.addForce(force)
            contexts.append(mm.Context(system, mm.VerletIntegrator(0.001), platform))
        if equal:
            for source in "AB":
                emit(0, 0, source, data["equal_distance_angstrom"], 1.0)
        else:
            for order in data["orders"]:
                nodes, weights = roots_genlaguerre(order, 0.5)
                for source, k in zip("AB", (ka, kb)):
                    for i, (x, w) in enumerate(zip(nodes, weights / weights.sum())):
                        emit(order, i, source, math.sqrt(x * kt / k), w)


if __name__ == "__main__":
    main()
