#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/electronic/smearing.h"
#include <complex>
#include <span>
#include <vector>

namespace ATV::cpu::pw::internal {

/// Charge constraint shared by all k points for one screened perturbation.
struct ChargeConstraint {
    AccReal numerator = 0, denominator = 0, magnitude = 0;
    AccReal shift() const;
};

/// Response of the density matrix within the computed bands of one k point,
/// restricted spin. Matrices are column major. Energies and width are in
/// Hartree.
class MetallicResponse {
    using Cx = std::complex<AccReal>;
    int bands;
    std::vector<AccReal> slope;

  public:
    MetallicResponse(std::span<const AccReal> eps, std::span<const AccReal> occ,
                     AccReal mu, AccReal width, electronic::Smearing kind,
                     int mp_order);
    /// Form U†VU, accumulating this k point's contribution to δμ.
    void project(int ng, const Cx* u, const Cx* vu, Cx* matrix, AccReal weight,
                 ChargeConstraint& charge) const;
    /// Replace matrix by δf and return U δf / 2 in out for the two-sided contraction.
    void apply(int ng, const Cx* u, Cx* matrix, AccReal shift, Cx* out) const;
};
} // namespace ATV::cpu::pw::internal
