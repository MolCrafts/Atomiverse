/// @file src/cpu/semiempirical/gfn2_pairs.h
/// @brief Molecular GFN2 coordination and its contraction with the energy slopes.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "dftb2_molecular_rows.h"
#include "xtb_system.h"

namespace ATV::cpu::semiempirical::internal
{
struct Gfn2Position
{
    std::array<StorageReal, 3> point{};
    std::array<ImageInt, 3> image{};

    bool operator==(const Gfn2Position&) const = default;
};

// Compare |scale (a - b + H (ia - ib))|^2 with (radius + tail)^2. The radius
// is scaled into [0.5, 1). The error bound selects an exact comparison,
// never extra reach. With different images the shift can nearly cancel
// the coordinate difference, so retain all terms in that case too.
inline bool within_cutoff(const Gfn2Position& a, const Gfn2Position& b, const Box& box, double scale, int exponent,
                          double radius, double tail)
{
    if (a.image == b.image)
    {
        double gap = -radius * radius;
        for (int d = 0; d < 3; ++d)
        {
            const double delta = std::scalbn(static_cast<double>(a.point[d]) - b.point[d], -exponent);
            const double scaled = delta * scale;
            gap += scaled * scaled;
        }
        if (!std::isfinite(gap) || std::abs(gap) > 8 * std::numeric_limits<double>::epsilon())
            return gap <= 0.;
    }

    // FMA splits each product into two parts. FastTwoSum keeps their
    // nonzero parts in increasing magnitude, so the last gives the sign.
    // Each component has two endpoints and up to three split cell products.
    // Splitting the unit conversion doubles these eight terms. Squaring
    // needs at most 16 * 17 / 2 products per axis and three for the cutoff.
    std::array<double, std::size_t{2} * (3 * 136 + 3)> parts{};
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
    auto add_product = [&](double x, double y) {
        const double product = std::fma(x, y, 0.);
        add(std::fma(x, y, -product));
        add(product);
    };
    for (int d = 0; d < 3; ++d)
    {
        std::array<double, 16> terms{a.point[d], -b.point[d]};
        int n = 2;
        for (int k = 0; k < 3; ++k)
        {
            // Widen before subtraction to cover the full image range.
            const double count = static_cast<double>(a.image[k]) - b.image[k];
            const double cell = box.cell()(d, k);
            if (count == 0. || cell == 0.)
                continue;
            const double shift = std::fma(cell, count, 0.);
            terms[n++] = shift;
            terms[n++] = std::fma(cell, count, -shift);
        }
        const int count = n;
        for (int k = 0; k < count; ++k)
        {
            const double value = std::scalbn(terms[k], -exponent);
            terms[k] = std::fma(value, scale, 0.);
            const double low = std::fma(value, scale, -terms[k]);
            if (low != 0.)
                terms[n++] = low;
        }
        for (int k = 0; k < n; ++k)
        {
            add_product(terms[k], terms[k]);
            for (int l = 0; l < k; ++l)
                add_product(2. * terms[k], terms[l]);
        }
    }
    add_product(-radius, radius);
    add_product(-2. * radius, tail);
    add_product(-tail, tail);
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

    void coordination(const LaunchContext& rows, std::span<int> seen, std::span<const Gfn2Position> positions,
                      const Box& box, double cutoff_scale, double position_scale, std::span<double> cn) const
    {
        dftb2::molecular_partners(rows, partners_, seen, "GFN2");
        const double cutoff = rows.runtime.md.full_pair_list->cutoff;
        if (!std::isfinite(cutoff) || cutoff <= 0.)
            throw std::runtime_error("GFN2 requires a finite positive NeighborList cutoff");
        // Split both length conversion products before
        // squaring so even a cutoff rounded up to the bond length stays short.
        const double converted = std::fma(cutoff, cutoff_scale, 0.);
        const double error = std::fma(cutoff, cutoff_scale, -converted);
        int exponent = 0;
        const double radius = std::frexp(converted, &exponent);
        const double tail = std::scalbn(error, -exponent);
        std::ranges::fill(cn, 0.);
        for_each([&](int i, int j, const Grad3&, double r, double contact) {
            // A skin entry or a closer periodic copy cannot extend the cutoff.
            if (!within_cutoff(positions[i], positions[j], box, position_scale, exponent, radius, tail))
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
