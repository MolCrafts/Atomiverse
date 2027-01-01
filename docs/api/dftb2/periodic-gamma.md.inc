## dftb2-periodic-gamma — Γ-point periodic SCC-DFTB2 — 1-D carbon chain {#dftb2-periodic-gamma}

### Method

Γ-point SCC-DFTB2 with `boundary = lattice`: lattice-summed two-centre
\(H^0\) and \(S\) and pair repulsive within the static SK cutoffs (element
`r_cut`), and the Ewald-summed \(\gamma\). When all \(L_d \gg r_\mathrm{cut}\)
only \(\mathbf{T}=\mathbf{0}\) contributes to \(H^0\)/\(S\). On this
homonuclear chain \(\Delta q\equiv 0\), so \(\gamma\) does not enter the
energy.

### Geometry

Two C atoms at (0, 0, 0) and (1.40, 0, 0) Å, orthorhombic \(L_x=2.8\) Å,
\(L_y=L_z=12.0\) Å: each carbon has nearest-neighbour contacts along \(\pm x\)
from the partner **and** its periodic images. The energy differs by several eV
from the same dimer with `DftbBoundary::cluster`. The reference record compares a
periodic polar cell with DFTB+.
