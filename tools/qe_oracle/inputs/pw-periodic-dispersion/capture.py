"""Capture PWSCF outputs, without evaluating any dispersion expressions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(deck, pw, destination):
    inputs = [deck]
    if 'O_ONCV' in deck.read_text():
        inputs.append(Path('tests/data/pw/O_ONCV_PBE-1.2.upf'))
    if 'H_GTH' in deck.read_text():
        inputs.append(Path('regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth'))
    raw = destination / (deck.stem + '.out')
    with tempfile.TemporaryDirectory() as scratch:
        for source in inputs:
            shutil.copyfile(source, Path(scratch) / ('input.in' if source == deck else source.name))
        start = time.perf_counter()
        with raw.open('w') as log:
            subprocess.run([pw, '-in', 'input.in'], cwd=scratch, stdout=log, check=True)
        elapsed = time.perf_counter() - start
    text = raw.read_text()
    version = re.search(r'Program PWSCF\s+v\.\s*(\S+)', text)[1]
    if version != '7.6' or 'convergence has been achieved' not in text or 'JOB DONE.' not in text:
        raise ValueError(f'Invalid QE run: {raw}')
    energy = re.findall(r'^!\s+total energy\s*=\s*(\S+)\s+Ry', text, re.M)[-1]
    count = int(re.search(r'nat=(\d+)', deck.read_text())[1])
    table = text.rsplit('Forces acting on atoms (cartesian axes, Ry/au):', 1)[1]
    rows = re.findall(r'atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([^\n]+)', table)[:count]
    if [int(index) for index, _ in rows] != list(range(1, count + 1)):
        raise ValueError('Unexpected force order')
    tensor = re.split(r'total\s+stress\s+\(Ry/bohr\*\*3\)[^\n]*\n', table)[-1].strip().splitlines()[:3]
    stress = [list(map(float, row.split()[:3])) for row in tensor]
    return dict(case=deck.stem, version=version, ranks=1, threads=int(os.environ['OMP_NUM_THREADS']),
                seconds=elapsed, sha256={path.name: digest(path) for path in [*inputs, raw, Path(pw)]},
                energy_ha=float(energy)/2, forces_ha_bohr=[float(value)/2 for _, row in rows for value in row.split()],
                stress_ev_a3=[stress[first][second]*13.605693122994/0.529177210903**3
                              for first, second in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pw', required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('w') as output:
        for deck in sorted(args.cases.glob('*.in'), reverse=True):
            line = json.dumps(capture(deck, args.pw, args.output.parent))
            print(line, flush=True)
            print(line, file=output, flush=True)
