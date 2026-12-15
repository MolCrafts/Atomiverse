"""Regenerate the regressions/pw/nc-upf-v1 UPF inputs.

Serializes an orthogonal change of basis of the s projector pair of the
tracked ONCVPSP Si PZ potential (tests/data/pw/Si_lda_nc.upf) as positional
UPF v1 and as XML UPF, each coupled and with the off-diagonal D removed.
Writes Si-{v1,xml}-{coupled,diagonal}.upf into the output directory (default:
the current one). The v1 files are archived in the regression case; the XML
files are regenerated on demand and identified by the sha256 in qe.json.
It runs neither solver and computes no reference observable.
"""

import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET


def rows(values):
    return '\n' + ''.join(' '.join(f'{value:.16E}' for value in values[start:start+4]) + '\n'
                          for start in range(0, len(values), 4))


def values(node):
    return list(map(float, node.text.split()))


source = Path(__file__).resolve().parents[2] / 'tests/data/pw/Si_lda_nc.upf'
os.chdir(sys.argv[1] if len(sys.argv) > 1 else '.')
root = ET.parse(source).getroot()
betas = root.findall('PP_NONLOCAL/*')[:6]
matrix = root.find('PP_NONLOCAL/PP_DIJ')
coupling = values(matrix)
first, second = coupling[0], coupling[7]
coupling[0] = (9 * first + 16 * second) / 25
coupling[7] = (16 * first + 9 * second) / 25
coupling[1] = coupling[6] = 12 * (second - first) / 25
columns = [values(node)[:196] for node in betas]
for index, (left, right) in enumerate(zip(*columns[:2])):
    columns[0][index] = (3 * left + 4 * right) / 5
    columns[1][index] = (-4 * left + 3 * right) / 5
for node, column in zip(betas, columns):
    assert int(node.get('cutoff_radius_index')) == 196
    node.text = rows(column + [0.] * (1510 - 196))

for variant in ('coupled', 'diagonal'):
    if variant == 'diagonal':
        coupling[1] = coupling[6] = 0.
    matrix.text = rows(coupling)
    ET.ElementTree(root).write(f'Si-xml-{variant}.upf', encoding='unicode')
    with open(f'Si-v1-{variant}.upf', 'w') as stream:
        stream.write('''<PP_INFO>
ONCVPSP Si PZ, rotated s projectors; see fixtures.py
</PP_INFO>
<PP_HEADER>
  0 Version Number
 Si Element
 NC Norm-Conserving
  F Nonlinear Core Correction
   SLA  PZ   NOGX NOGC     PZ   Exchange-Correlation functional
  4.0 Z valence
 -7.50088618100 Total energy
  0.0 0.0 Suggested cutoffs
  2 Max angular momentum
  1510 Number of points in mesh
  2 6 Number of Wavefunctions, Number of Projectors
 Wavefunctions nl l occ
 3S 0 2.0
 3P 1 2.0
</PP_HEADER>
<PP_MESH>
''')
        for tag in ('PP_R', 'PP_RAB'):
            stream.write(f'<{tag}>{root.find("PP_MESH/" + tag).text}</{tag}>\n')
        stream.write('</PP_MESH>\n<PP_LOCAL>' + root.find('PP_LOCAL').text + '</PP_LOCAL>\n<PP_NONLOCAL>\n')
        for index, column in enumerate(columns):
            stream.write(f'<PP_BETA>\n{index+1} {index//2} Beta L\n196' + rows(column)
                         + f'1.95 1.95\n3{"SPD"[index//2]}\n</PP_BETA>\n')
        pairs = [(row+1, col+1, coupling[6*row+col]) for row in range(6)
                 for col in range(row, 6) if coupling[6*row+col]]
        stream.write(f'<PP_DIJ>\n{len(pairs)} Number of nonzero elements\n')
        for row, col, value in pairs:
            stream.write(f'{row} {col} {value:.16E}\n')
        stream.write('</PP_DIJ>\n</PP_NONLOCAL>\n<PP_PSWFC>\n')
        for orbital in root.find('PP_PSWFC'):
            stream.write(f'{orbital.get("label")} {orbital.get("l")} 2.0' + orbital.text)
        stream.write('</PP_PSWFC>\n<PP_RHOATOM>' + root.find('PP_RHOATOM').text + '</PP_RHOATOM>\n')
    for encoding in ('xml', 'v1'):
        path = Path(f'Si-{encoding}-{variant}.upf')
        path.write_text(''.join(line.rstrip() + '\n' for line in path.read_text().splitlines()))
