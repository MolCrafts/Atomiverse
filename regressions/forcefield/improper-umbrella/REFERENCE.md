# Ordered umbrella impropers

Run `python tools/lammps_oracle/pin_improper_umbrella.py` with the
LAMMPS 22 Jul 2025 Python module. The deck is
`tools/lammps_oracle/inputs/in.umbrella`. The printed records in
`pins.jsonl` include one-based [type,I,J,K,L] rows, [K,w0 in degrees]
parameters, a cubic side in Å, pe and eimp in eV, forces in tag order
(eV/Å) and improper pressure times volume divided by nktv2p in eV
(xx,yy,zz,xy,xz,yz).

For local Evaluate and zero-step MD in metal units, subtract one from
each tuple field and convert degrees to radians. Compare energy,
energy_improper, every Cartesian force and each stress component at
1e-8 relative. Require exact zeros on the planar case where the normal
projection vanishes and the signed cosine is +1. The positive case must
fail if the sign reversal is removed.

The equations follow [ImproperUmbrella::coeff and compute](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/MOLECULE/improper_umbrella.cpp)
and [Improper::ev_tally](https://github.com/lammps/lammps/blob/stable_22Jul2025/src/improper.cpp).
For u=IJ, v=IK and h=IL, normalize u×v and h to n and q. With c=n·q,
s is the signed square root of 1−c². The sign is negative for
h·u/|u| + h·v/|v| > 0. Equal strict signs determine that decision without
normalization. For b=(dE/ds)c/s and p=q−cn, the J,K,L forces are
b(v×p)/|u×v|, b(p×u)/|u×v| and b(n−cq)/|h|. I balances the sum.
The virial uses J as origin. Work is linear in the number of tuples.
