/// @file cpu/scf/gf2.cpp
/// @brief Uncompressed one-shot GF2 on canonical RHF orbitals.
/// Backhouse, Holzmann & Booth, JCTC 17, 3414 (2021).
#include "atomiverse/cpu/scf/gf2.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{
namespace
{
constexpr double kWeightTol = 1e-11;

/// The two contiguous MO ranges are also the two sectors of G0.
std::size_t occupied_count(const RealVector& occ, const RealVector& eps)
{
    const auto n = eps.size();
    std::size_t occupied = 0;
    for (std::size_t p = 0; p < n; ++p)
    {
        if (occ(p) == 1.0 && p == occupied)
        {
            ++occupied;
        }
        else if (occ(p) != 0.0)
        {
            throw std::invalid_argument("GF2::solve: expected integer occupied-first orbitals");
        }
        if (!std::isfinite(eps(p)) || (p > 0 && eps(p) < eps(p - 1)))
            throw std::invalid_argument("GF2::solve: expected finite canonical energies in ascending order");
    }
    if (occupied == 0 || occupied == n || eps(occupied - 1) >= eps(occupied))
        throw std::invalid_argument("GF2::solve: need separated occupied and virtual orbitals");
    return occupied;
}

/// Canonical G0 has unit couplings, so the three internal lines simply index
/// the MO tensor. Store V transposed for contiguous runs of the third line.
struct SelfEnergy
{
    std::vector<double> energy;
    RealMatrix coupling_transpose;
};

SelfEnergy self_energy(const RealVector& eps, std::size_t occupied, const xt::xtensor<double, 4>& eri)
{
    const auto n = eps.size();
    const auto count = n * occupied * (n - occupied);
    std::vector<double> d(count);
    auto vt = RealMatrix::from_shape({count, n});
    std::size_t k = 0;
    const auto sector = [&](std::size_t begin, std::size_t end, std::size_t other, std::size_t width) {
        for (auto i = begin; i < end; ++i)
        {
            for (auto j = begin; j < i; ++j)
            {
                // For A=(xi|ja), B=(xj|ia), these two columns factor the
                // spin sum 2 AA^T + 2 BB^T - AB^T - BA^T at the same energy.
                for (std::size_t a = 0; a < width; ++a)
                    d[k + a] = d[k + width + a] = eps(i) + eps(j) - eps(other + a);
                for (std::size_t x = 0; x < n; ++x)
                {
                    for (std::size_t a = 0; a < width; ++a)
                    {
                        const double direct = eri(x, i, j, other + a);
                        const double exchange = eri(x, j, i, other + a);
                        vt(k + a, x) = std::sqrt(1.5) * (direct - exchange);
                        vt(k + width + a, x) = std::sqrt(0.5) * (direct + exchange);
                    }
                }
                k += 2 * width;
            }
            // Equal indices have only the opposite-spin contribution.
            for (std::size_t a = 0; a < width; ++a)
                d[k + a] = 2 * eps(i) - eps(other + a);
            for (std::size_t x = 0; x < n; ++x)
            {
                for (std::size_t a = 0; a < width; ++a)
                    vt(k + a, x) = eri(x, i, i, other + a);
            }
            k += width;
        }
    };
    sector(0, occupied, occupied, n - occupied);
    sector(occupied, n, 0, occupied);

    // Compact both sectors once. Auxiliary order does not affect the resolvent.
    std::size_t kept = 0;
    for (std::size_t q = 0; q < count; ++q)
    {
        double weight = 0.0;
        for (std::size_t x = 0; x < n; ++x)
            weight += vt(q, x) * vt(q, x);
        if (!std::isfinite(weight) || !std::isfinite(d[q]))
            throw std::runtime_error("GF2::solve: non-finite self-energy");
        if (weight < kWeightTol)
            continue;
        d[kept] = d[q];
        if (kept != q)
        {
            for (std::size_t x = 0; x < n; ++x)
                vt(kept, x) = vt(q, x);
        }
        ++kept;
    }
    d.resize(kept);
    return {std::move(d), std::move(vt)};
}

/// For H = Q T Q^T and T Z = Z diag(w), only the physical rows of Q Z
/// enter the residues. Apply the reflectors to the row selector P first:
/// (P Q) Z costs O(n * dim^2) instead of a cubic full back transformation.
void diagonalize(const RealVector& eps, const SelfEnergy& se, RealVector& w, RealMatrix& u)
{
    const int n = static_cast<int>(eps.size());
    const int m = static_cast<int>(se.energy.size());
    const int dim = n + m;
    RealMatrix h = xt::zeros<double>({dim, dim});
    for (int p = 0; p < n; ++p)
    {
        h(p, p) = eps(p);
        if (m > 0)
            std::copy_n(&se.coupling_transpose(0, p), m, &h(n, p));
    }
    for (int k = 0; k < m; ++k)
        h(n + k, n + k) = se.energy[k];

    const int lwork = 1 + 4 * dim + dim * dim;
    const int liwork = 3 + 5 * dim;
    auto work = RealVector::from_shape({static_cast<std::size_t>(lwork)});
    std::vector<int> iwork(liwork);
    std::vector<double> off(dim);
    std::vector<double> tau(dim);
    int info = 0;
    dsytrd_("L", &dim, h.data(), &dim, w.data(), off.data(), tau.data(), work.data(), &lwork, &info);
    if (info)
        throw std::runtime_error("GF2::solve: Dyson tridiagonal reduction failed");

    const auto diagonal = w;
    const auto adjacent = off;
    auto z = RealMatrix::from_shape({w.size(), w.size()});
    dstedc_("I", &dim, w.data(), off.data(), z.data(), &dim, work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info)
        throw std::runtime_error("GF2::solve: Dyson eigensolve failed");

    // Orthogonal invariance: ||H Q z - w Q z|| = ||T z - w z||.
    for (int q = 0; q < dim; ++q)
    {
        double norm2 = 0.0;
        for (int i = 0; i < dim; ++i)
        {
            double residual = (diagonal(i) - w(q)) * z(i, q);
            if (i > 0)
                residual += adjacent[i - 1] * z(i - 1, q);
            if (i + 1 < dim)
                residual += adjacent[i] * z(i + 1, q);
            norm2 += residual * residual;
        }
        if (!std::isfinite(norm2) || norm2 > 1e-18)
            throw std::runtime_error("GF2::solve: Dyson residual exceeds 1e-9 Hartree");
    }

    RealMatrix rows = xt::zeros<double>({n, dim});
    for (int p = 0; p < n; ++p)
        rows(p, p) = 1.0;
    dormtr_("R", "L", "N", &n, &dim, h.data(), &dim, tau.data(), rows.data(), &n, work.data(), &lwork, &info);
    if (info)
        throw std::runtime_error("GF2::solve: Dyson orbital projection failed");
    linalg::internal::gemm('N', 'N', n, dim, dim, 1.0, rows.data(), n, z.data(), dim, 0.0, u.data(), n);
}

/// Galitskii–Migdal correlation at the HF cut, equal to canonical MP2.
double energy_mp2_gm(const RealVector& eps, const SelfEnergy& se, std::size_t occupied)
{
    double corr = 0.0;
    for (std::size_t p = 0; p < occupied; ++p)
    {
        for (std::size_t k = 0; k < se.energy.size(); ++k)
        {
            if (se.energy[k] >= eps(occupied))
            {
                const double v = se.coupling_transpose(k, p);
                corr += v * v / (eps(p) - se.energy[k]);
            }
        }
    }
    return corr;
}
} // namespace

template <typename Method>
GF2<Method>::GF2(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
GF2Result GF2<Method>::solve() const
{
    const Method& mf = *mf_;
    if (!mf.has_result() || !mf.converged())
        throw std::runtime_error("GF2::solve: call calc_energy(frame) and converge RHF first");

    const auto& det = mf.determinant();
    using Spin = SlaterDeterminant::Spin;
    const auto& c = det.coefficients(Spin::alpha);
    const auto& eps = det.orbital_energies(Spin::alpha);
    const auto& occ = det.occupations(Spin::alpha);
    const auto n = eps.size();
    if (!det.restricted() || det.generalized() || c.shape(1) != n || occ.size() != n)
        throw std::runtime_error("GF2::solve: invalid closed-shell RHF determinant");
    const auto occupied = occupied_count(occ, eps);

    constexpr auto limit = std::numeric_limits<int>::max();
    if (n > limit || occupied > (limit - n) / n / (n - occupied))
        throw std::length_error("GF2::solve: auxiliary space exceeds BLAS index range");
    const auto pack = mf.integral_view_();
    const int nmo = static_cast<int>(n);
    const auto se = self_energy(
        eps, occupied, pack.ERI.size() ? ao2mo_full(pack.ERI, c, nmo) : ao2mo_full(pack.eri_working(), c, nmo));
    const auto dim = n + se.energy.size();
    // DSTEDC with tridiagonal eigenvectors requires 1 + 4D + D^2 work elements.
    if (1 + 4 * dim + dim * dim > limit)
        throw std::length_error("GF2::solve: uncompressed Dyson workspace exceeds LAPACK index range");
    auto u = RealMatrix::from_shape({n, dim});
    auto w = RealVector::from_shape({dim});
    diagonalize(eps, se, w, u);

    GF2Result out;
    out.n_occ = static_cast<int>(occupied);
    out.mf_energy_ha.assign(eps.begin(), eps.end());
    out.pole_energy_ha.assign(w.begin(), w.end());
    // Find the adjacent-pole midpoint nearest the requested electron count.
    std::vector<double> weight(dim);
    double error = 2.0 * out.n_occ;
    std::size_t cut = 0;
    for (std::size_t q = 0; q < dim; ++q)
    {
        for (std::size_t p = 0; p < n; ++p)
            weight[q] += u(p, q) * u(p, q);
        const double next = error - 2 * weight[q];
        if (cut == 0 && next <= 0)
        {
            cut = std::abs(error) < std::abs(next) ? q : q + 1;
            out.electron_count_error = cut == q ? error : next;
        }
        error = next;
    }
    if (cut == 0 || cut == dim || w(cut - 1) >= w(cut))
        throw std::runtime_error("GF2::solve: no separated Dyson chemical-potential cut");

    for (std::size_t p = 0; p < n; ++p)
    {
        const std::size_t begin = p < occupied ? 0 : cut;
        const std::size_t end = p < occupied ? cut : dim;
        std::size_t best = end;
        const auto rank = [&](std::size_t q) { return std::tuple{-u(p, q) * u(p, q), std::abs(w(q) - eps(p)), q}; };
        for (auto q = begin; q < end; ++q)
        {
            if (weight[q] < kWeightTol)
                continue;
            if (p == occupied - 1 || best == end || rank(q) < rank(best))
                best = q;
            if (p == occupied)
                break;
        }
        if (best == end)
            throw std::runtime_error("GF2::solve: no physical pole on required side of cut");
        out.qp_energy_ha.push_back(w(best));
    }
    out.ip_ev = -out.qp_energy_ha[occupied - 1] * units::kHartreeInEv;
    out.ea_ev = out.qp_energy_ha[occupied] * units::kHartreeInEv;
    out.gap_ev = out.ip_ev + out.ea_ev;
    out.e_corr = energy_mp2_gm(eps, se, occupied);
    out.e_tot = mf.energy() + out.e_corr;
    out.converged = std::abs(out.electron_count_error) < 1e-6;
    return out;
}

template class GF2<RHF>;
} // namespace ATV::cpu::scf
