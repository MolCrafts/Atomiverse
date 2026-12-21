#!/usr/bin/env python3
"""Offline long-contraction value/derivative pins; tests never run PySCF.

PySCF 2.15.1, gto/moleintor.py / libcint v6.2.0 int2e_cart/int2e_ip1_cart;
Apache-2.0, Copyright The PySCF Developers / Qiming Sun.
"""
import hashlib
import math
from pathlib import Path
import numpy as np
import pyscf
from pyscf import gto, lib
assert pyscf.__version__ == '2.15.1'
lib.num_threads(1)
xyz = [[.1,-.2,.3],[.8,.1,-.4],[-.2,.6,.5],[.3,-.5,.9]]
primitives = [[10.**(-3+i*.875), (-1 if i==3 else 1)*(.1+.03*i)] for i in range(9)]
mol=gto.M(atom=[('H',r) for r in xyz],basis={'H':[[0,*primitives]]},unit='Bohr',verbose=0)
alpha=mol.bas_exp(0)
coeff=mol._env[mol._bas[0,gto.PTR_COEFF]:][:9]/math.sqrt(4*math.pi)
values=[];derivatives=[]
for omega in [0.,.3]:
    with mol.with_range_coulomb(omega):
        values.append(mol.intor_by_shell('int2e_cart',(0,1,2,3)).item())
        derivatives.append([-mol.intor_by_shell('int2e_ip1_cart',q,comp=3).reshape(3) for q in [(0,1,2,3),(1,0,2,3),(2,3,0,1),(3,2,0,1)]])
def initializer(value):
    a=np.asarray(value)
    return ('{'+','.join(initializer(row) for row in a)+'}') if a.ndim else format(float(a),'.17g')
source=Path(__file__)
output=source.parents[2]/'tests/cpu/scf/pins/eri_derivative_long.h'
output.write_text('// Offline PySCF 2.15.1 / libcint v6.2.0, Apache-2.0.\n'
    '// Generator SHA256: '+hashlib.sha256(source.read_bytes()).hexdigest()+'\n'
    '#pragma once\nnamespace eri_derivative_long {\n'
    +'inline constexpr double alpha[9]='+initializer(alpha)+';\n'
    +'inline constexpr double coeff[9]='+initializer(coeff)+';\n'
    +'inline constexpr double xyz[4][3]='+initializer(xyz)+';\n'
    +'inline constexpr double values[2]='+initializer(values)+';\n'
    +'inline constexpr double derivatives[2][4][3]='+initializer(derivatives)+';\n}\n')
print(output)
