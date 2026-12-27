"""Compare neutral Γ cells to matching DFTB+ supercells and the dilute limit."""

from dampxh import HA, HERE, INPUTS, av, check

CELLS = INPUTS.with_name("dftb3-ewald")

if __name__ == "__main__":
    energies = check("ewald.tag", CELLS, av.DftbBoundary.lattice)
    water = (HERE / "dampxh.tag").read_text().split("mermin_energy", 1)[1]
    isolated = float(water.splitlines()[1]) * HA
    errors = [abs(energies[f"vac{length}"] - isolated) for length in (12, 24, 48)]
    assert errors[0] > errors[1] > errors[2]
