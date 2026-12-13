"""Normalize only completed, live QE 7.6 calculations."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools/qe_oracle/inputs/pw-spin-smear-stress'))
from capture import parse, sha


def pin(work):
    output = work / 'qe.out'
    text = output.read_text()
    data = parse(text)
    forces = data['forces_ry_bohr']
    if not (re.search(r'PWSCF v\.7\.6\s', data['engine'] or '') and data['converged']
            and len(forces) == 3 and len(data.get('stress_voigt_ev_ang3', [])) == 6):
        raise ValueError(f'Incomplete or wrong QE run: {work}')
    return dict(engine=data['engine'], energy_ha=data['energy_ry'] / 2,
                entropy_ha=data['entropy_energy_ry'] / 2,
                forces_ha_bohr=[component / 2 for row in forces for component in row],
                stress_ev_ang3=data['stress_voigt_ev_ang3'],
                sha256={name: sha(work / name) for name in ('h3.in', 'H_GTH_PBE_q1.gth', 'qe.out')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pins = {state: pin(args.root / f'qe-{state}') for state in ('reference', 'plus-xx', 'minus-xx')}
    args.out.write_text(json.dumps(pins, allow_nan=False, indent=2) + '\n')
