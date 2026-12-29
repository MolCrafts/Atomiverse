/// Spin-orbital IP-ADC(2) in the intermediate-state representation
/// (Schirmer, Cederbaum & Walter, Phys. Rev. A 28, 1237 (1983)).
/// Core-valence separation projects only the ionized space
/// (Cederbaum, Domcke & Schirmer, Phys. Rev. A 22, 206 (1980)).
#include "atomiverse/cpu/scf/adc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"
#include "atomiverse/cpu/scf/internal/uadc_ip.h"
#include "atomiverse/cpu/scf/uhf.h"

namespace ATV::cpu::scf
{
namespace
{
using internal::UadcIp;
using Matrix = UadcIp::Matrix;
using Tensor = UadcIp::Tensor;
using Spin = SlaterDeterminant::Spin;

struct Orbitals
{
    const RealVector& eps;
    Matrix occ, virt, core;

    Orbitals(const SlaterDeterminant& det, Spin spin, std::optional<int> n_core, int n_basis)
        : eps(det.orbital_energies(spin))
    {
        const auto& coeff = det.coefficients(spin);
        const auto& f = det.occupations(spin);
        const int o = det.n_electrons(spin);
        const int c = n_core.value_or(o);
        if (c < 0 || c > o || (n_core && !c))
            throw std::invalid_argument("UADC n_core must be positive and fit both occupied spaces");
        if (eps.size() != coeff.shape(1) || f.size() != eps.size() ||
            coeff.shape(0) != static_cast<std::size_t>(n_basis))
            throw std::invalid_argument("UADC inconsistent orbital dimensions");
        for (std::size_t p = 0; p < eps.size(); ++p)
        {
            if (!std::isfinite(eps(p)) || (p && eps(p) < eps(p - 1)) ||
                f(p) != (p < static_cast<std::size_t>(o) ? 1. : 0.))
                throw std::invalid_argument("UADC requires canonical orbitals with integer Aufbau occupations");
        }
        occ = xt::view(coeff, xt::all(), xt::range(0, o));
        virt = xt::view(coeff, xt::all(), xt::range(o, eps.size()));
        core = xt::view(coeff, xt::all(), xt::range(0, c));
    }

    [[nodiscard]] int o() const { return static_cast<int>(occ.shape(1)); }
    [[nodiscard]] int v() const { return static_cast<int>(virt.shape(1)); }
    [[nodiscard]] int c() const { return static_cast<int>(core.shape(1)); }
};

std::array<int, 2> sector_dimensions(const std::array<Orbitals, 2>& spaces, int n_states)
{
    std::array<int, 2> dimensions{};
    long long total = 0;
    for (int spin = 0; spin < 2; ++spin)
    {
        const auto& s = spaces[spin];
        long long dim = s.c();
        for (const auto& t : spaces)
        {
            dim += UadcIp::doubles(s.o(), s.c(), t.o(), t.c(), t.v(), &s == &t);
            if (static_cast<long long>(s.v()) * t.o() * t.v() > std::numeric_limits<int>::max())
                throw std::overflow_error("UADC amplitude width exceeds BLAS integer range");
        }
        if (dim > std::numeric_limits<int>::max())
            throw std::overflow_error("UADC sector exceeds BLAS integer range");
        dimensions[spin] = static_cast<int>(dim);
        total += dim;
    }
    if (n_states < 1 || n_states > total)
        throw std::invalid_argument("UADC n_states must be positive and fit the selected ionization space");

    return dimensions;
}

double cache_error(const internal::IntegralView& ints, const SlaterDeterminant& det, const internal::ExactJK*& cache,
                   std::optional<internal::ExactJK>& refined)
{
    // Refine screened quartets once. If the Cartesian Frobenius bound
    // amplified by four MO transforms is significant, use exact ERIs.
    double error = 0;
    if (cache)
    {
        auto bound = cache->coulomb_cache_frobenius_bound();
        if (bound && *bound > 1e-20)
        {
            refined.emplace(ints, *cache, 1e-26);
            cache = &*refined;
            bound = cache->coulomb_cache_frobenius_bound();
        }
        if (bound && *bound > 0)
        {
            double norm = 0;
            for (Spin spin : {Spin::alpha, Spin::beta})
            {
                Matrix coeff = det.coefficients(spin);
                if (ints.spherical())
                    coeff = xt::linalg::dot(ints.c2s, coeff);
                norm = std::max(norm, coefficient_norm_squared(coeff));
            }
            error = *bound * norm * norm;
        }
        if (!bound || !(error <= 1e-16))
        {
            cache = nullptr;
            error = 0;
        }
    }
    return error;
}

// Stream the full MP2 sum once per channel. Store only core rows for
// X = t g^T, columns indexed by (d,l,e). The reversed unlike-spin view
// updates the beta holes without a second transform or energy sum.
double contract(const Orbitals& s, const Orbitals& t, const Tensor& ovov, Matrix& holes, bool reverse)
{
    const bool same = &s == &t;
    const int c = s.c();
    const int width = s.v() * t.o() * t.v();
    Matrix g = xt::empty<double>({c, width});
    Matrix amp = xt::empty_like(g);
    double energy = 0;
    for (int i = 0; i < (reverse ? c : s.o()); ++i)
    {
        int col = 0;
        for (int d = 0; d < s.v(); ++d)
        {
            const double gap = s.eps(i) - s.eps(s.o() + d);
            for (int l = 0; l < t.o(); ++l)
            {
                for (int e = 0; e < t.v(); ++e)
                {
                    double value = reverse ? ovov(l, e, i, d) : ovov(i, d, l, e);
                    if (same)
                        value -= ovov(i, e, l, d);
                    const double denominator = gap + (t.eps(l) - t.eps(t.o() + e));
                    const double amplitude = value / denominator;
                    if (!reverse)
                        energy += amplitude * value;
                    if (i < c)
                    {
                        g(i, col) = value;
                        amp(i, col++) = amplitude;
                    }
                }
            }
        }
    }
    Matrix x = xt::empty<double>({c, c});
    linalg::internal::gemm('T', 'N', c, c, width, 1., g.data(), width, amp.data(), width, 0., x.data(), c);
    // The positive ionization block is -epsilon - (X + X^T) / 4
    // for like spins, with twice this correction for unlike spins.
    for (int i = 0; i < c; ++i)
    {
        for (int j = 0; j < c; ++j)
            holes(i, j) -= (same ? .25 : .5) * (x(i, j) + x(j, i));
    }
    return same ? .25 * energy : energy;
}
} // namespace

IPADC2Result ADC<UHF>::cvs_ip_adc2(std::optional<int> n_core, int n_states) const
{
    if (mf_.coulomb() != Coulomb::Direct || mf_.density_fitting() != RI::None)
        throw std::invalid_argument("UADC requires direct Coulomb without density fitting");
    if (!mf_.has_result() || mf_.stages_stale_)
        throw std::runtime_error("UADC: converge UHF with calc_energy(frame) under the current settings first");
    const auto& det = mf_.determinant();
    const auto ints = mf_.integral_view_();
    const std::array spaces{Orbitals(det, Spin::alpha, n_core, ints.n_basis),
                            Orbitals(det, Spin::beta, n_core, ints.n_basis)};
    const auto dimensions = sector_dimensions(spaces, n_states);

    const auto* cache = mf_.post_hf_coulomb_cache_();
    std::optional<internal::ExactJK> refined;
    const double error = cache_error(ints, det, cache, refined);
    Tensor dense;
    if (!cache && !ints.ERI.size())
        dense = ints.eri_working();
    const auto transform = [&](const Orbitals& bra, const Matrix& left, const Matrix& right) {
        if (cache)
            return ao2mo_cached_ov(*cache, bra.occ, bra.virt, left, right);
        return internal::ao2mo_block(ints.ERI.size() ? ints.ERI : dense, bra.occ, bra.virt, left, right);
    };

    IPADC2Result result;
    std::array<Matrix, 2> holes;
    for (int i = 0; i < 2; ++i)
    {
        const auto& s = spaces[i];
        holes[i] = xt::zeros<double>({s.c(), s.c()});
        for (int k = 0; k < s.c(); ++k)
            holes[i](k, k) = -s.eps(k);
    }
    double uncertainty = 8 * error;
    for (int i = 0; i < 2; ++i)
    {
        const auto& s = spaces[i];
        if (!s.o() || !s.v())
            continue;
        for (int j = i; j < 2; ++j)
        {
            const auto& t = spaces[j];
            if (!t.o() || !t.v())
                continue;
            // Ordered spectra make these the extreme MP2 denominators.
            mp_denominator(s.eps(0), t.eps(0), s.eps.back(), t.eps.back());
            const double gap = -mp_denominator(s.eps(s.o() - 1), t.eps(t.o() - 1), s.eps(s.o()), t.eps(t.o()));
            if (gap < 1e-14)
                throw std::invalid_argument("UADC near-singular MP2 denominator");
            const auto ovov = transform(s, t.occ, t.virt);
            result.e_corr_mp2_ha += contract(s, t, ovov, holes[i], false);
            if (i != j)
                contract(t, s, ovov, holes[j], true);
            // Triangle inequality for t g^T and MP2: exchange doubles
            // each norm, and the inverse denominator is bounded by 1/gap.
            if (error > 0)
            {
                const double norm = std::sqrt(xt::sum(xt::square(ovov))());
                uncertainty += 4 * error * (2 * norm + error) / gap;
            }
        }
    }
    if (!std::isfinite(result.e_corr_mp2_ha) || !(uncertainty <= 1e-10))
        throw std::runtime_error("UADC cannot certify finite MP2 and ionization energies");

    for (int i = 0; i < 2; ++i)
    {
        const auto& s = spaces[i];
        if (!s.c())
            continue;
        UadcIp sector(std::move(holes[i]), dimensions[i] - s.c());
        for (const auto& t : spaces)
        {
            if (t.o() && t.v())
                sector.append(transform(t, s.occ, s.core), s.eps, t.eps, t.c(), &s == &t);
        }
        const auto roots = sector.solve(std::min(n_states, dimensions[i]));
        for (double root : roots)
            result.energy_ev.push_back(root * units::kHartreeInEv);
    }
    std::ranges::sort(result.energy_ev);
    result.energy_ev.resize(n_states);
    return result;
}
} // namespace ATV::cpu::scf
