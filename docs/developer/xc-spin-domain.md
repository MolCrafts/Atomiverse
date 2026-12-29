# Spin-density domain and derivative contracts

The public analytic XC point evaluator and the derivative of a composed,
regularized grid energy need explicit, separate contracts at a density floor.
The current PBE-family point law is preserved. Its negative-density extension
and its exact floor/fully polarized boundaries do not acquire variational
qualification from CPU/CUDA parity or ordinary positive-density tests.

## Choosing the PBE endpoint convention

Use `ATV::electronic::PbeEndpoint::LowDensity` to evaluate polarized
PBE at nonnegative spin densities with a physical gradient Gram matrix.
The default `Native` convention preserves existing calculations, including
GPW. The C++ `rounded_pw92` flag affects only native evaluation. The analytic
selector always uses LibXC’s PW92 coefficients. Other functionals reject
the analytic selector. No LibXC installation
is required for evaluation.

```cpp
#include "atomiverse/cpu/xc/xc_functional.h"
#include <iostream>

int main() {
    using namespace ATV::cpu::xc;
    const auto point = evaluate_xc(XCType::PBE, 0.2, 0, 0.02, 0, 0, false,
        ATV::electronic::PbeEndpoint::LowDensity);
    std::cout << point.vrho_beta << '\n'; // about 118.179 Ha
}
```

Densities are in bohr$^{-3}$ and gradient products in bohr$^{-8}$.
Below a total density of $10^{-15}$ all six outputs vanish. At and above
that threshold each density is raised to at least $10^{-15}$. Exchange
vanishes for a spin at the floor. The analytic potentials apply at the
sanitized point and omit the floor Jacobian. Energy per volume uses the
original total density. The spin grid returns energy per electron and
takes the same final selector after `SpinDensityPolicy`. Select
`PositivePart` for the projected map below or `RawFunctional` for
prepared inputs with both potentials retained.

At zero gradient the analytic sigma derivatives can remain nonzero even
when the grid flux vanishes. For example, at spin densities $(0, 6\times 10^{-7})$,
the beta-beta derivative is about 0.931461689528 in atomic units
after exchange and correlation nearly cancel. At $(2.4, 0)$ the raw beta
potential is about -0.345873482951 Ha. `PositivePart` masks that potential
because the beta density is zero.

## Mixed gradient derivative in a dilute tail

For PBE and PW86PBE, exchange treats the two spins separately. Only PBE
correlation contributes to the derivative of energy per volume with
respect to the gradient dot product. Read it at index 4 in atomic units.

```python
from atomiverse import xc

point = (5e-11, 5e-11, 2e-20, 2e-20, 2e-20)
for name in ("PBE", "PW86PBE"):
    print(xc.evaluate_xc(name, *point)[4])  # about 2.46578301e-5
```

Use the default `Native` endpoint for PW86PBE. The point evaluator uses
the Quantum ESPRESSO gradient mask for PW86 exchange. Molecular batches
retain the analytic exchange derivative at zero gradient. This distinction
affects the diagonal derivatives and leaves the mixed derivative unchanged.

## Why the raw-energy derivative proposal was not adopted

A retained PBE probe at alpha density 0.2 and beta density -0.01 has analytic
beta potential about 99.42 Ha, while differentiating its literal raw composite
energy gives about -0.03354 Ha. A scratch chain-rule implementation preserves
the primal energies and differentiates that composition, including its smooth
piecewise branches. This mathematical property does not establish compatibility
with the existing public physical operator.

Actual LibXC 7.0.0 evaluations at alpha=0.2, beta=0 and zero gradient give
beta potential -0.2479485160 Ha with default thresholds, and -0.2479759008 Ha
with both exchange/correlation density floors set to 1e-15. The current CPU
value is -0.2479758895 Ha; the raw-composite proposal instead gives
-0.03090038974 Ha. These are distinct limiting conventions, even without a
minority-gradient singularity. With sigma_aa=0.02 the default LibXC, adjusted
LibXC and CPU values are 11.59022655, 118.65256358 and 118.21053158 Ha;
changing thresholds is not a monotone numerical convergence argument.

LibXC's wrapper sanitizes density/sigma arguments, then calls its generated
analytic evaluator; it does not apply the sanitization Jacobian to returned
potentials. This source observation explains why differentiating the whole
wrapper is a different operation. See the [LibXC 7 GGA wrapper](https://gitlab.com/libxc/libxc/-/raw/7.0.0/src/work_gga_inc.c),
[threshold setters](https://gitlab.com/libxc/libxc/-/raw/7.0.0/src/functionals.c)
and [manual](https://libxc.gitlab.io/manual/libxc-5.1.x/).

The difference is observable through the current GPW public method. On a
matched fixed-occupation H2 alpha2/beta0 fixture, the proposal changes energy
by at most 3.2e-15 Ha and alpha levels by about 2.6e-12 Ha, but changes PBE's
published beta canonical levels from approximately [238.647, 296.109,
675.437, 707.450] Ha to [-0.115, 0.311, 0.782, 1.583] Ha. This comparison
shows a compatibility change; it does not independently qualify either
virtual spectrum. GpwResult publishes beta virtual levels even with no
occupied beta orbitals. Current Bands/DOS admission requires both spins
occupied, and current unrestricted TDA/TDDFT is LSDA-only.

The published levels above used the unshifted 80 Ry H2 case from
`51f6c53ad` with raw grid densities. The GPW density preparation added
in `70d568fd9` changes the empty-channel operator even at fixed geometry
and occupations. The recovered input and the comparison with the earlier
grid evaluator are in [`scf/xc_spin_domain`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/xc_spin_domain/REFERENCE.md).

## Projected plane-wave and prepared GPW inputs

For raw spin densities $r_s$, the projected point takes $p_s=\max(r_s,0)$
and gradients $g_s=D r_s$ of the original fields. At smooth points the
periodic quadrature adjoint gives

$$
V_a = \mathbf{1}_{r_a>0} v_a -
\nabla\cdot(2v_{aa}g_a+v_{ab}g_b).
$$

Exchange the spin indices for $V_b$. At zero the local term selects the
inactive side. The flux remains active because projection acts only on
the local density argument. Applying this rule to a regularized analytic
potential defines an operator. Equality to a derivative of the literal
energy also requires the inner point derivatives to agree.

GPW PBE instead clips both spins at zero, sets both to zero for a clipped
sum at or below $10^{-10}$ and otherwise raises each to at least
$10^4\epsilon_{\rm double}$ in bohr$^{-3}$. It keeps the original gradients
and both prepared local potentials, including an empty channel. The
same record distinguishes this convention
from the projected map and records the LibXC 7.2.2 endpoint comparison.

## Requirements for a future discrete extension

A grid caller needing a variational extension must specify its primal energy,
admitted density/gradient domain and pullback together. Density projection,
spin floors, zeta clipping and sigma guards have different derivatives;
masking an established potential cannot generally differentiate an unchanged
raw-density energy. Exact kinks require an explicit one-sided or subgradient
convention. A central finite difference across a kink is not an oracle for
one branch's derivative.

Retain positive, unsaturated-domain qualification separately from raw negative
compatibility behavior. Qualify occupied-density variations and published
virtual/response operators separately at an exactly inactive spin channel.
No global replacement is approved by the present study.

## Evaluating a spin point in Python

Use densities in electrons per Bohr³ and gradient dot products in Bohr⁻⁸.
The point result contains energy density in Ha/Bohr³, two local potentials
in Ha and three Gram derivatives in Ha·Bohr⁵, ordered aa, ab, bb.

```python
from atomiverse import xc

policy = xc.PbeEndpoint.LowDensity
f, va, vb, saa, sab, sbb = xc.evaluate_xc("PBE", 0.2, 0.0, endpoint=policy)
print(vb)  # about -0.247975889 Ha
```

Omitting `endpoint` selects `Native`. The analytic option requires PBE.
Its endpoint potentials omit derivatives of the internal floors, so a
finite difference across a floor can give a different answer.

With the CUDA plane-wave extension, supply a C-contiguous float64 array.
The first two rows are spin densities. The next six are the alpha and
beta xyz gradients in Bohr⁻⁴.

```python
import numpy as np
from atomiverse import xc

grid = np.zeros((8, 64))
grid[0] = 0.2
grid[5] = 0.004
result = xc.xc_pbe_spin_grid("PBE", grid, endpoint=xc.PbeEndpoint.LowDensity)
qa, qb = result[:3], result[3:6]
va, vb, epsilon = result[6:]
```

The standalone Python call copies the nonempty grid directly from NumPy
to device memory and copies the results directly into a new NumPy array.
It waits for the copy to finish before returning the array.
For repeated evaluations on a resident
grid, use C++ `ATV::cuda::xc::xc_pbe_spin_grid` with your stream and
device buffers. Restore all six gradient arrays before each evaluation,
since the kernel overwrites them with fluxes. Fluxes are in Ha·Bohr,
potentials in Ha and energy per electron in Ha. The default
`SpinDensityPolicy.PositivePart` masks local potentials at nonpositive
densities and retains both raw gradients. Pass
`policy=xc.SpinDensityPolicy.RawFunctional` for unprojected inputs and
unmasked potentials. GPW still prepares its own densities and uses Native.
