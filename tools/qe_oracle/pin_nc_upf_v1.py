"""QE 7.6 pins for regressions/pw/nc-upf-v1 (skew Si2, positional UPF v1).

``capture`` parses one completed pw.x run of gamma.in or k222.in into its
entry of qe.json; ``check`` compares a native energy/forces/stress record
(its ``case`` names the entry) to that pin. Offline only: this never runs QE
or reimplements its algorithm.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

try:
    from .pin_nc_upf_kb_force import LIMITS, compare
except ImportError:  # run as a script
    from pin_nc_upf_kb_force import LIMITS, compare


def parse(text):
    lines = text.splitlines()
    evidence = {}

    def locate(key, pattern, start=0):
        for index in range(start, len(lines)):
            if re.search(pattern, lines[index]):
                evidence[key] = index + 1
                return index
        raise ValueError(f'missing {key}')

    def numeric(index, size):
        if index >= len(lines):
            raise ValueError('truncated table')
        values = [float(field) for field in lines[index].split()]
        if len(values) != size or not all(map(math.isfinite, values)):
            raise ValueError('invalid stress record')
        return values

    locate('program', r'Program PWSCF v\.7\.6\s')
    if text.count('Program PWSCF') != 1 or 'convergence NOT achieved' in text:
        raise ValueError('expected one converged SCF')
    energy = next((index for index in reversed(range(len(lines)))
                   if lines[index].lstrip().startswith('!')), None)
    if energy is None:
        raise ValueError('missing total energy')
    match = re.fullmatch(r'\s*!\s+total energy\s*=\s*(\S+)\s+Ry\s*', lines[energy])
    if not match or not math.isfinite(total := float(match[1])):
        raise ValueError('invalid final total energy')
    evidence['energy'] = energy + 1
    converged = locate('convergence', 'convergence has been achieved', energy)
    header = locate('forces', r'Forces acting on atoms .*Ry/au', converged)
    index = header + 1
    while index < len(lines) and not lines[index].strip():
        index += 1
    forces = []
    for atom in (1, 2):
        if index >= len(lines):
            raise ValueError('truncated forces')
        match = re.fullmatch(rf'\s*atom\s+{atom}\s+type\s+1\s+force\s*=\s*(.*)', lines[index])
        if not match:
            raise ValueError('missing total force')
        components = list(map(float, match[1].split()))
        if len(components) != 3 or not all(map(math.isfinite, components)):
            raise ValueError('invalid total force')
        forces.extend(value / 2 for value in components)
        evidence[f'atom{atom}'] = index + 1
        index += 1
    header = locate('stress', r'total\s+stress\s+\(Ry/bohr\*\*3\)', index)
    matrix = [numeric(header + offset, 6) for offset in (1, 2, 3)]
    locate('done', r'JOB DONE\.', header + 4)
    stress = []
    for row, col in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        if matrix[row][col] != matrix[col][row]:
            raise ValueError('asymmetric stress')
        stress.append(matrix[row][col] * 13.605693 / 0.5291772083**3)
    return dict(energy=total / 2, forces=forces, stress=stress, lines=evidence)


def pin(deck, upf, output):
    text = output.read_text()
    result = parse(text)
    checksum = re.search(r'MD5 check sum:\s*([0-9a-f]{32})', text)
    if not checksum or checksum[1] != hashlib.md5(upf.read_bytes()).hexdigest():
        raise ValueError('QE did not read the supplied UPF')
    result['sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in [('input', deck), ('upf', upf), ('output', output)]}
    return result


def capture(args):
    pins = json.loads(args.json.read_text()) if args.json.exists() else {}
    pins[args.case] = pin(args.input, args.upf, args.output)
    args.json.write_text(json.dumps(pins, indent=2, allow_nan=False) + '\n')


def check(args):
    native = json.loads(args.native.read_text())
    report = compare(native, json.loads(args.pin.read_text())[native['case']])
    report['case'] = native['case']
    report['limits'] = LIMITS
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(not report['passed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    entry = commands.add_parser('capture', help='parse pw.out into one qe.json entry')
    entry.add_argument('--case', required=True,
                       help='entry name, e.g. gamma-v1-coupled or k222-xml-diagonal')
    for option in ('input', 'upf', 'output', 'json'):
        entry.add_argument('--' + option, type=Path, required=True)
    entry.set_defaults(run=capture)
    gate = commands.add_parser('check', help='compare a native record to its pin')
    gate.add_argument('native', type=Path)
    gate.add_argument('pin', type=Path)
    gate.set_defaults(run=check)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
