"""Capture signed MP1 and Gaussian two-atom Gamma phonons with QE."""

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from tools.qe_oracle.pin_dfpt_gamma import arguments, capture


def main():
    args = arguments()
    decks = Path(__file__).parent / "inputs/pw-dfpt-mp"
    data = Path(__file__).resolve().parents[2] / "tests/data/pw"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    for prefix, upf, ph in [
        ("si", "Si_lda_nc.upf", decks.parent / "pw-dfpt-gamma/ph.in"),
        ("al", "Al_pz_nc.upf", decks / "al.ph"),
    ]:
        for kind in ("mp", "gaussian"):
            deck = decks / f"{prefix}.in"
            with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
                scf = Path(tmp) / deck.name
                scf.write_text(deck.read_text().replace("'mp'", f"'{kind}'"))
                record, xml = capture(args, scf, ph, data / upf, prefix)
            output = ET.fromstring(xml).find("output")
            bands = output.find("band_structure")
            occ = [list(map(float, row.text.split()))
                   for row in bands.findall("ks_energies/occupations")]
            values = [f for row in occ for f in row]
            if len(occ) != 8 or max(abs(row[-1]) for row in occ) > 1e-8:
                raise ValueError(f"Check mesh and empty tail {prefix}: {[row[-1] for row in occ]}")
            if not any(0.01 < f < 0.99 for f in values):
                raise ValueError("No fractional occupation")
            if kind == "mp" and min(values) >= 0 and max(values) <= 1:
                raise ValueError("No signed MP occupations")
            record.update(element=prefix, smearing=kind, occupations=occ,
                          electrons=float(bands.findtext("nelec")),
                          fermi_ha=float(bands.findtext("fermi_energy")),
                          free_energy_ha=float(output.findtext("total_energy/etot")))
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
