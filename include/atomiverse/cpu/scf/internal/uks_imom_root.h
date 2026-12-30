/// @file cpu/scf/internal/uks_imom_root.h
/// @brief Check retention of a UKS particle and hole after orbital relaxation.
#pragma once

#include <cmath>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/scf/delta_scf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf::internal
{

inline void validate_imom_root(const RealMatrix& overlap, const SlaterDeterminant& reference,
                               const SlaterDeterminant& final_det, SlaterDeterminant::Spin spin, int from, int to,
                               DeltaScfResult& out)
{
    // q(v) = (S v)^T P_spin (S v) in the original ground MO basis.
    const auto& coefficients = final_det.coefficients(spin);
    const auto& occupations = final_det.occupations(spin);
    const auto projection = [&](int index) {
        const RealVector v = xt::linalg::dot(overlap, xt::view(reference.coefficients(spin), xt::all(), index));
        const RealVector overlaps = xt::linalg::dot(xt::transpose(coefficients), v);
        double q = 0;
        for (std::size_t i = 0; i < occupations.size(); ++i)
            q += occupations(i) * overlaps(i) * overlaps(i);
        return q;
    };
    out.particle_character = projection(to);
    out.hole_character = projection(from);
    if (!std::isfinite(out.delta_e_ev) || out.delta_e_ev <= 0 || !std::isfinite(*out.particle_character) ||
        !std::isfinite(*out.hole_character) || !(*out.particle_character > *out.hole_character))
        throw std::runtime_error("UKS::delta_scf: collapsed or ambiguous excited root");
}

} // namespace ATV::cpu::scf::internal
