"""Drop the two terminal f channels from the ONCVPSP Si fixture."""
import re
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
if re.findall(r'angular_momentum="(\d+)"', source) != list('00112233'):
    raise ValueError('unexpected ONCVPSP ordering')
source = source.replace('number_of_proj="8"', 'number_of_proj="6"').replace('l_max="3"', 'l_max="2"')
source = re.sub(r'   <PP_BETA\.7\b.*?</PP_BETA\.8>\n', '', source, flags=re.S)
matrix = re.search(r'<PP_DIJ [^>]+>(.*?)</PP_DIJ>', source, re.S)
values = matrix[1].split()
if len(values) != 64:
    raise ValueError('expected 8x8 D')
keep = [value for index, value in enumerate(values) if index // 8 < 6 and index % 8 < 6]
rows = [''.join(value.rjust(20) for value in keep[start:start+4]) for start in range(0, 36, 4)]
control = source[:matrix.start(1)] + '\n' + '\n'.join(rows) + '\n   ' + source[matrix.end(1):]
Path(sys.argv[2]).write_text(control.replace('size="  64" columns="4"', 'size="  36" columns="4"'))
