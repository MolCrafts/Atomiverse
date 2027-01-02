/// @file src/cpu/semiempirical/gfn2_matrices.cpp
/// @brief Full molecular AO matrices from the accepted SCC orbitals.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "gfn2_common.h"
#include <span>

namespace ATV::cpu::semiempirical
{
const linalg::RealMatrix& GFN2::last_overlap_matrix() const
{
    require_molecular_result_();
    return overlap_;
}

linalg::RealMatrix GFN2::last_density_matrix() const
{
    require_molecular_result_();
    if (density_complete_)
        return density_;

    // A zero overlap does not imply a zero density. When SCC skipped distant
    // blocks, form the full C diag(f) Cᵀ only for callers requesting it.
    using internal::gfn2::active_columns;
    const auto n = occupations_.size();
    const auto dim = static_cast<int>(n);
    linalg::RealMatrix p({n, n});
    if (n_occ_ == 0)
    {
        p.fill(0.);
        return p;
    }
    linalg::RealMatrix weighted({n, static_cast<std::size_t>(active_columns(occupations_))});
    const auto accumulate = [&](const linalg::RealMatrix& c, std::span<const double> f, double prior) {
        const int active = active_columns(f);
        internal::gfn2::weight_orbitals(c, f, active, weighted);
        linalg::internal::gemm('N', 'T', dim, dim, active, 1., weighted.data(), dim, weighted.data(), dim, prior,
                               p.data(), dim);
    };
    if (spin_scale_ == 0.)
    {
        accumulate(alpha_, occupations_, 0.);
    }
    else
    {
        accumulate(alpha_, alpha_occupations_, 0.);
        if (n_paired_)
            accumulate(beta_, beta_occupations_, 1.);
    }
    return p;
}
} // namespace ATV::cpu::semiempirical
