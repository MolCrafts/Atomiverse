/// @file src/cpu/semiempirical/gfn2_pairs.h
/// @brief Molecular GFN2 coordination and its contraction with the energy slopes.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "dftb2_molecular_rows.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical::internal
{
// The radius is scaled into [0.5, 1). Near equality the three squares,
// two additions and radius square can together lose several low bits.
// Use the error bound only to select the comparison, never as extra reach.
inline bool within_cutoff(double x, double y, double z, double radius)
{
    const double gap = x * x + y * y + z * z - radius * radius;
    if (!std::isfinite(gap) || std::abs(gap) > 4 * std::numeric_limits<double>::epsilon())
        return gap <= 0.;

    // Compute the sign of x^2 + y^2 + z^2 - radius^2. FMA splits each
    // product into two parts. FastTwoSum keeps their nonzero parts in
    // increasing magnitude, so the largest remaining part gives the sign.
    std::array<double, 8> parts{};
    std::size_t size = 0;
    auto add = [&](double term) {
        std::size_t kept = 0;
        for (std::size_t k = 0; k < size; ++k)
        {
            double other = parts[k];
            if (std::abs(term) < std::abs(other))
                std::swap(term, other);
            const double sum = term + other;
            const double low = other - (sum - term);
            if (low != 0.)
                parts[kept++] = low;
            term = sum;
        }
        if (term != 0.)
            parts[kept++] = term;
        size = kept;
    };
    auto add_product = [&](double a, double b) {
        const double product = std::fma(a, b, 0.);
        add(std::fma(a, b, -product));
        add(product);
    };
    add_product(x, x);
    add_product(y, y);
    add_product(z, z);
    add_product(-radius, radius);
    return size == 0 || parts[size - 1] < 0.;
}

// GFN2 coordination number CN' (Bannwarth et al. 2019): double-exponential
// counting f(R) = [1 + e^{-k_a(R0/R - 1)}]^{-1} [1 + e^{-k_b((R0+R_s)/R - 1)}]^{-1}
// with R0 = 4/3 (R_A^cov + R_B^cov) [Bohr], k_a = 10, k_b = 20, R_s = 2 Bohr.
inline double cn_count(double r, double r0)
{
    if (r < 1e-12)
        return 0;
    const double rco = (4.0 / 3.0) * r0;
    const double fa = 1.0 / (1.0 + std::exp(-basis_data::kGfn2CnKa * (rco / r - 1.0)));
    const double fb = 1.0 / (1.0 + std::exp(-basis_data::kGfn2CnKb * ((rco + basis_data::kGfn2CnShift) / r - 1.0)));
    return fa * fb;
}

inline double dcn_count_dr(double r, double r0)
{
    if (r < 1e-12)
        return 0;
    const double rco = (4.0 / 3.0) * r0;
    const double ea = std::exp(-basis_data::kGfn2CnKa * (rco / r - 1.0));
    const double eb = std::exp(-basis_data::kGfn2CnKb * ((rco + basis_data::kGfn2CnShift) / r - 1.0));
    const double fa = 1.0 / (1.0 + ea);
    const double fb = 1.0 / (1.0 + eb);
    // df/dr = -e k R0' / r^2 / (1+e)^2 for each factor.
    const double dfa = -fa * fa * ea * basis_data::kGfn2CnKa * rco / (r * r);
    const double dfb = -fb * fb * eb * basis_data::kGfn2CnKb * (rco + basis_data::kGfn2CnShift) / (r * r);
    return dfa * fb + fa * dfb;
}

class Gfn2Pairs
{
    using Grad3 = std::array<double, 3>;
    using Element = basis_data::Gfn2ElementRow;
    std::span<const Grad3> xyz_;
    std::span<const Element* const> elements_;
    std::span<int> partners_;

    // Molecular CN' has no finite cutoff. Visit each distinct pair once in
    // both passes, using the same owner rows even after the nested SCC solve.
    template <class Visit>
    void for_each(Visit visit) const
    {
        const auto nat = xyz_.size();
        for (int i = 0; i < static_cast<int>(nat); ++i)
        {
            const auto row = partners_.subspan(static_cast<std::size_t>(i) * (nat - 1), nat - 1);
            for (const int j : row)
            {
                if (j >= i)
                    continue;
                Grad3 delta{};
                const double r = internal::distance(xyz_[i], xyz_[j], delta.data());
                visit(i, j, delta, r,
                      elements_[i]->rcov * units::kAngstromInBohr + elements_[j]->rcov * units::kAngstromInBohr);
            }
        }
    }

  public:
    Gfn2Pairs(std::span<const Grad3> xyz, std::span<const Element* const> elements, std::span<int> partners)
        : xyz_(xyz), elements_(elements), partners_(partners)
    {
    }

    void coordination(const LaunchContext& rows, std::span<int> seen, std::span<const Grad3> positions,
                      units::Conversion run_to_input, double scale, std::span<double> cn) const
    {
        dftb2::molecular_partners(rows, partners_, seen, "GFN2");
        const double cutoff = rows.runtime.md.full_pair_list->cutoff * scale;
        if (!std::isfinite(cutoff) || cutoff <= 0.)
            throw std::runtime_error("GFN2 requires a finite positive NeighborList cutoff");
        // Scale by a power of two to keep the cutoff square in range.
        int exponent = 0;
        const double radius = std::frexp(cutoff, &exponent);
        std::ranges::fill(cn, 0.);
        for_each([&](int i, int j, const Grad3&, double r, double contact) {
            // A skin entry or a closer periodic copy cannot extend the cutoff.
            // Convert the displacement once. Scaling each endpoint first
            // would make equality depend on the choice of origin. Divide
            // by the run length in input units (e.g. exactly 10 Å/nm).
            const auto& a = positions[i];
            const auto& b = positions[j];
            const double dx = std::scalbn(run_to_input.inverse(a[0] - b[0]), -exponent);
            const double dy = std::scalbn(run_to_input.inverse(a[1] - b[1]), -exponent);
            const double dz = std::scalbn(run_to_input.inverse(a[2] - b[2]), -exponent);
            if (!within_cutoff(dx, dy, dz, radius))
                throw std::runtime_error("GFN2: increase the NeighborList cutoff to cover the unwrapped molecule");
            const double count = cn_count(r, contact);
            cn[i] += count;
            cn[j] += count;
        });
    }

    // Each pair adds f(r) to both CN' values. Contract their energy slopes
    // directly in O(N²) time with O(1) extra space per pair, without a Jacobian.
    void add_gradient(std::span<const double> dEdcn, std::span<Grad3> g) const
    {
        for_each([&](int i, int j, const Grad3& delta, double r, double contact) {
            if (r < 1e-12)
                return;
            const double weight = (dEdcn[i] + dEdcn[j]) * dcn_count_dr(r, contact) / r;
            for (int d = 0; d < 3; ++d)
            {
                g[i][d] += weight * delta[d];
                g[j][d] -= weight * delta[d];
            }
        });
    }
};
} // namespace ATV::cpu::semiempirical::internal
