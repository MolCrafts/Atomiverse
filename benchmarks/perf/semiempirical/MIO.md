# mio-1-1 Slater-Koster data

The mio data are (c) 2017 Marcus Elstner, Karlsruher Institut fuer Technologie.
The [original data and usage notes](https://github.com/dftbparams/mio/tree/v1.1.0)
and these transcribed tables are licensed under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).
The data are supplied without warranties.

Publications arising from use of these data must cite the following
references for the elements used, as requested in the
[original README](https://github.com/dftbparams/mio/blob/v1.1.0/README).

- H, C, N and O: Elstner et al., Phys. Rev. B 58, 7260 (1998).
- Sulfur pairs: J. Mol. Struct. (THEOCHEM) 541, 185 (2001).
- Phosphorus pairs: Gaus, Cui and Elstner, J. Chem. Theory Comput. 7, 931-948 (2011).

The P and S tables use the ordered files from release v1.1.0
(263e52419ce15222c864df9b3f6fbf58bfbdfa0f). The headers group contacts
with H/C/N/O by P or S and put P-P, P-S, S-P and S-S in the PS table.
The transcription expands repeated values, retains the first nGrid - 1
radial rows, separates columns, omits unused d channels and shares
identical arrays. Spline knots and coefficients are stored separately.
The angular momentum order of the added columns is sd sigma, pd sigma,
pd pi, dd sigma, dd pi and dd delta for both hopping and overlap.

The original authors caution that phosphorus reaction energies can have
large errors, especially when the types of bonds change.
