## Oracle {#oracle}

The sections below use **xtb 6.7.1** (`edcfbbe`). The glycine aldehyde
comparison uses **xtb 6.8.0** (`103e542`). Both run with one thread.

```text
oracle: xtb
oracle_version: 6.7.1 (edcfbbe)
```

**Near-eq H₂O** (`xtb mol.xyz --gfn 2 --chrg 0 --uhf 0`): 6 AO, 4 shells, 8
electrons; HOMO–LUMO 14.519 eV; Mulliken \(q(\mathrm{O})=-0.563\),
\(q(\mathrm{H})=0.282/0.281\).

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | **−5.070383095219** | Eh |
| SCC | −5.104517627658 | Eh |
| isotropic ES | +0.031400392671 | Eh |
| anisotropic ES | +0.000610908598 | Eh |
| anisotropic XC | −0.000805309300 | Eh |
| dispersion | −0.000141270483 | Eh |
| repulsion | +0.034134532439 | Eh |

**Stretched H₂O** (`xtb mol.xyz --gfn 2 --chrg 0 --uhf 0 --acc 1.0 --grad`): 6 AO, 4 shells, 8 electrons;
HOMO–LUMO 10.606 eV; Mulliken \(q(\mathrm{O})=-0.549\),
\(q(\mathrm{H})=0.271/0.277\).

| Quantity | Value | Unit |
| -------- | ----: | ---- |
| Total energy | **−5.058625058504** | Eh |
| SCC | −5.080060971331 | Eh |
| isotropic ES | +0.031320691734 | Eh |
| anisotropic ES | +0.001306928885 | Eh |
| anisotropic XC | −0.000150463849 | Eh |
| dispersion | −0.000143706605 | Eh |
| repulsion | +0.021435912826 | Eh |
| HOMO–LUMO | 10.605534434298 | eV |
| \(\|\nabla E\|\) | 0.109121448851 | Eh/\(a_0\) |

xtb \(\nabla E\) [Eh/\(a_0\)]:

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| O | −7.5243103995119×10⁻² | −1.7310256877367×10⁻² | ~0 |
| H1 | +7.5511039446358×10⁻² | +1.5529339054184×10⁻² | ~0 |
| H2 | −2.6793545123835×10⁻⁴ | +1.7809178231828×10⁻³ | ~0 |

On both geometries the Atomiverse energy agrees with xtb within
\(10^{-7}\) eV.

**xtb y-gradient orientation artifact.** At the stretched orientation (O at
the origin, H1 on the \(x\) axis) the O / H1 \(y\)-gradients xtb 6.7.1 prints
are not the derivative of its own energy. Central FD of xtb 6.7.1 energies
(\(h=10^{-3}\) Å) gives \(g_{O,y}=-1.942\times10^{-3}\),
\(g_{H1,y}=+1.620\times10^{-4}\) Eh/\(a_0\); xtb on the same molecule rotated
0.5 rad about \(z\) and translated prints \(-1.943\times10^{-3}\) /
\(+1.620\times10^{-4}\) (rotated back); tblite 0.4.0 prints
\(-1.9425\times10^{-3}\) / \(+1.6183\times10^{-4}\); Atomiverse gives
\(-1.9428\times10^{-3}\) / \(+1.6203\times10^{-4}\). The tabled
\(-1.731\times10^{-2}\) / \(+1.553\times10^{-2}\) are not GFN2 gradients.
Atomiverse matches FD of xtb’s own energies, rotated-frame xtb and tblite
0.4.0 to \(\le 1\times10^{-6}\) Eh/\(a_0\).
