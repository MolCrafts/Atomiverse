"""Capture the ordered, fixed-occupation QE 7.6 Si2 observables only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def number(token):
    value = float(token.replace('D', 'E'))
    if not math.isfinite(value):
        raise ValueError('nonfinite QE observable')
    return value


def capture(deck, upf, output):
    lines = output.read_text().splitlines()
    evidence = {}

    def record(index):
        evidence[index + 1] = lines[index]
        return lines[index]

    def one(pattern):
        matches = [(index, match) for index, line in enumerate(lines)
                   if (match := re.search(pattern, line))]
        if len(matches) != 1:
            raise ValueError(f'expected one QE record: {pattern}')
        index, match = matches[0]
        record(index)
        return index, match

    one(r'Program PWSCF\s+v\.\s*7\.6\s')
    one(r'JOB DONE\.')
    iterations = int(one(r'convergence has been achieved in\s+(\d+) iterations')[1][1])
    count = int(one(r'number of k points=\s*(\d+)')[1][1])
    if count != (1 if 'K_POINTS gamma' in deck.read_text() else 8):
        raise ValueError('wrong k count')
    start, _ = one(r'^\s*cryst\. coord\.\s*$')
    weights = []
    for index in range(count):
        row = re.fullmatch(r'\s*k\(\s*(\d+)\) = \(([^)]+)\), wk =\s*(\S+)\s*',
                           record(start + index + 1))
        if not row or int(row[1]) != index + 1 or number(row[3]) != 2 / count:
            raise ValueError('incorrect spin-summed QE weight or ordering')
        if list(map(number, row[2].split())) != [0.5 * ((index >> bit) & 1) for bit in (2, 1, 0)]:
            raise ValueError('unexpected crystal coordinates')
        weights.append(number(row[3]))
    energy = number(one(r'^!\s+total energy\s*=\s*(\S+)\s+Ry')[1][1]) / 2
    start, _ = one(r'Forces acting on atoms \(cartesian axes, Ry/au\):')
    forces = []
    for index in range(start + 1, len(lines)):
        if not lines[index].strip() and not forces:
            continue
        if not lines[index].lstrip().startswith('atom'):
            break
        row = re.fullmatch(r'\s*atom\s+(\d+)\s+type\s+1\s+force\s*=\s*(.*)', record(index))
        if not row or int(row[1]) != len(forces) // 3 + 1 or len(row[2].split()) != 3:
            raise ValueError('invalid or unordered force record')
        forces.extend(number(token) / 2 for token in row[2].split())
    if len(forces) != 6:
        raise ValueError('expected two Si forces')
    start, _ = one(r'total\s+stress\s+\(Ry/bohr\*\*3\)')
    tensor = []
    for index in range(start + 1, start + 4):
        row = record(index).split()
        if len(row) != 6:
            raise ValueError('incomplete stress row')
        tensor.append(list(map(number, row[:3])))
    factor = .5 * 27.211386245988 * 1.8897261245650618**3
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    return dict(version='7.6', iterations=iterations, weights=weights, energy=energy,
                forces=forces, stress=[tensor[row][col] * factor for row, col in pairs],
                input_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),
                upf_sha256=hashlib.sha256(upf.read_bytes()).hexdigest(),
                lines=dict(sorted(evidence.items())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('input', 'upf', 'output', 'json'):
        parser.add_argument('--' + option, required=True, type=Path)
    args = parser.parse_args()
    args.json.write_text(json.dumps(capture(args.input, args.upf, args.output), indent=2) + '\n')
