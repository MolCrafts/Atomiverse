/// @file src/cpu/semiempirical/dftb2_charge_derivatives.cpp
/// @brief Static molecular SCC response in the basis of atomic Mulliken charges.
#include "dftb2_workspace.h"
#include "dftb_molecular_rows.h"

#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::semiempirical
{
namespace
{
using internal::GammaLattice;
using linalg::RealMatrix;
using xt::linalg::dot;

// A derivative block is oriented from atom a to b. Keep only the elements
// touching a requested displacement, in the selected part of the molecule.
struct Element
{
    int a, b, i, j;
    std::array<double, 3> dh, ds;
};

template <class Pairs>
std::vector<Element> derivatives(const Pairs& pairs, std::span<const int> first, std::span<const int> column)
{
    std::vector<Element> entries;
    RealMatrix dh[3];
    RealMatrix ds[3];
    for (int k = 0; k < 3; ++k)
    {
        dh[k].resize({9, 9});
        ds[k].resize({9, 9});
    }
    for (int a = 0; a < static_cast<int>(column.size()); ++a)
    {
        pairs.bonds(a, [&](int b, double dx, double dy, double dz, double r, const auto&, double) {
            if ((column[a] < 0 && column[b] < 0) || r > pairs.cutoff(a, b))
                return;
            pairs.derivative(a, b, dx, dy, dz, r, dh, ds);
            for (int j = first[b]; j < first[b + 1]; ++j)
            {
                for (int i = first[a]; i < first[a + 1]; ++i)
                {
                    Element entry{a, b, i, j, {}, {}};
                    for (int k = 0; k < 3; ++k)
                    {
                        entry.dh[k] = dh[k](i - first[a], j - first[b]) / Pairs::length;
                        entry.ds[k] = ds[k](i - first[a], j - first[b]) / Pairs::length;
                    }
                    entries.push_back(entry);
                }
            }
        });
    }
    return entries;
}

// Mixed derivative of the band energy with respect to a local electron
// potential and a displacement. At fixed potentials, dE/dv_A is population A.
// Differentiate the density P and energy-weighted density W in the MO basis
// using the divided differences of f(e) and e f(e). Rotations within a
// degenerate occupied or empty subspace cancel.
void band_response(const RealMatrix& h0, const RealMatrix& overlap, std::span<const int> first,
                   std::span<const double> shift, int occupied, std::span<const Element> entries,
                   std::span<const int> column, RealMatrix& chi, RealMatrix& rhs)
{
    const int n = first.back();
    RealMatrix c = RealMatrix::from_shape(h0.shape());
    internal::dftb2::apply_shift(h0, overlap, shift, c);
    linalg::RealVector eps = linalg::RealVector::from_shape({static_cast<std::size_t>(n)});
    internal::FactoredOrbitals solver(n);
    solver.factor(overlap);
    solver.diagonalize(c, eps);
    solver.backtransform(c, n);
    if (occupied > 0 && occupied < n && eps(occupied) - eps(occupied - 1) <= 1e-12)
        throw std::runtime_error("DFTB2 charge derivatives require a gap at the occupied frontier");

    const RealMatrix sc = dot(overlap, c);
    RealMatrix p = RealMatrix::from_shape(c.shape());
    internal::build_density(c, n, occupied, 2., p);
    RealMatrix dp = RealMatrix::from_shape(c.shape());
    RealMatrix dw = RealMatrix::from_shape(c.shape());
    std::vector<double> populations(n);
    const int atoms = static_cast<int>(column.size());
    for (int site = 0; site < atoms; ++site)
    {
        dp.fill(0.);
        dw.fill(0.);
        for (int i = 0; i < occupied; ++i)
        {
            for (int j = i; j < n; ++j)
            {
                double twice_projector = 0.;
                for (int mu = first[site]; mu < first[site + 1]; ++mu)
                    twice_projector += c(mu, i) * sc(mu, j) + sc(mu, i) * c(mu, j);
                if (j >= occupied)
                    dp(i, j) = dp(j, i) = twice_projector / (eps(i) - eps(j));
                dw(i, j) = dw(j, i) = j < occupied ? twice_projector : eps(i) * dp(i, j);
            }
        }
        const RealMatrix density = dot(c, dot(dp, xt::transpose(c)));
        const RealMatrix weighted = dot(c, dot(dw, xt::transpose(c)));
        internal::ps_diagonal(density, overlap, n, populations);
        for (int a = 0; a < atoms; ++a)
            chi(a, site) = std::accumulate(populations.begin() + first[a], populations.begin() + first[a + 1], 0.);

        for (const auto& [a, b, i, j, dh, ds] : entries)
        {
            const double h = 2. * density(i, j);
            const double s =
                density(i, j) * (shift[i] + shift[j]) - 2. * weighted(i, j) + (site == a || site == b ? p(i, j) : 0.);
            for (int k = 0; k < 3; ++k)
            {
                const double slope = h * dh[k] + s * ds[k];
                if (column[a] >= 0)
                    rhs(site, column[a] + k) -= slope;
                if (column[b] >= 0)
                    rhs(site, column[b] + k) += slope;
            }
        }
    }
}

// Explicit derivative of V = gamma * excess + V_external at fixed excess.
// Coulomb derivatives include neighbours beyond the Slater-Koster cutoff.
void fixed_potential(const DFTB2& method, const Frame& frame, const GammaLattice& gamma,
                     std::span<const double> hardness, std::span<const double> excess, std::span<const int> column,
                     std::span<double> potential, RealMatrix& dv)
{
    const int n = frame.nlocal();
    const std::array xyz{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    const auto& samples = method.external_potential();
    const auto& gradient = method.external_potential_gradient();
    const auto& field = method.electric_field();
    for (int a = 0; a < n; ++a)
    {
        potential[a] = gamma.potential(excess, a) + (samples ? (*samples)[a] : 0.);
        for (int k = 0; k < 3; ++k)
        {
            potential[a] += field[k] * xyz[k][a];
            if (column[a] >= 0)
                dv(a, column[a] + k) += field[k] + (gradient ? (*gradient)[a][k] : 0.);
        }
        for (int b : gamma.upper_neighbors(a))
        {
            if (column[a] < 0 && column[b] < 0)
                continue;
            const double r = std::hypot(xyz[0][b] - xyz[0][a], xyz[1][b] - xyz[1][a], xyz[2][b] - xyz[2][a]);
            const double slope = internal::dftb_gamma::dgamma_dr_eV(r, hardness[a], hardness[b]) / r;
            for (int k = 0; k < 3; ++k)
            {
                const double derivative = slope * (xyz[k][b] - xyz[k][a]);
                for (int displaced : {a, b})
                {
                    if (column[displaced] < 0)
                        continue;
                    const int j = column[displaced] + k;
                    const double value = displaced == a ? -derivative : derivative;
                    dv(a, j) += value * excess[b];
                    dv(b, j) += value * excess[a];
                }
            }
        }
    }
}
} // namespace

std::vector<double> DFTB2::charge_derivatives(std::optional<std::span<const int>> atoms) const
{
    const auto& snapshot = workspace_->molecular_frame;
    if (!snapshot.has_value())
        throw std::logic_error("DFTB2 charge derivatives require a converged cluster calculation");
    const auto& frame = *snapshot;
    const int n = frame.nlocal();
    if (last_charges().empty() || last_charges().size() != static_cast<std::size_t>(n))
        throw std::logic_error("DFTB2 charge derivatives require a converged cluster calculation");
    const std::size_t count = atoms ? atoms->size() : last_charges().size();
    if (!count)
        throw std::invalid_argument("DFTB2 charge derivatives need at least one atom");
    std::vector<int> column(n, -1);
    for (std::size_t row = 0; row < count; ++row)
    {
        const int a = atoms ? (*atoms)[row] : static_cast<int>(row);
        if (a < 0 || a >= n || column[a] >= 0)
            throw std::invalid_argument("DFTB2 charge derivatives need distinct zero-based atom indices in range");
        column[a] = 3 * static_cast<int>(row);
    }
    if (multiplicity_ != 1 || electronic_temperature_ != 0 || shell_resolved_scc_ || onsite_ ||
        !hubbard_correction_.empty() || solvation() || range_separation_)
    {
        throw std::invalid_argument("DFTB2 charge derivatives need closed-shell atomic SCC at 0 K without "
                                    "solvation, orbital corrections or range separation");
    }
    if (!point_charges_.empty())
        throw std::invalid_argument("DFTB2 charge derivatives require a calculation without external point charges");
    if (external_potential_ && !external_potential_gradient_)
        throw std::invalid_argument("DFTB2 charge derivatives need gradients of the sampled external potential");

    const internal::MolecularRows rows(true, frame, nullptr);
    if (!rows.list())
        throw std::runtime_error("DFTB2 charge derivatives require a full molecular NeighborList");
    const std::array xyz{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    const auto* x = xyz[0].data();
    const auto* y = xyz[1].data();
    const auto* z = xyz[2].data();
    const bool mio = sk_set_ == DftbSkSet::MioSketch;
    std::vector<int> offsets(n + 1);
    std::iota(offsets.begin(), offsets.end(), 0);
    std::vector<double> hardness(n);
    const auto species = frame.span(kAtom_atomic_number);
    for (int a = 0; a < n; ++a)
    {
        hardness[a] = mio ? internal::dftb2::element_row(species[a]).hubbard_u
                          : workspace_->sk_element(species[a]).hubbard_u * units::kHartreeInEv;
    }
    const GammaLattice gamma(std::move(offsets), hardness, x, y, z, *rows.list());
    const auto size = last_charges().size();
    RealMatrix kernel = RealMatrix::from_shape({size, size});
    for (int a = 0; a < n; ++a)
        std::copy_n(gamma.row(a), n, &kernel(0, a));
    RealMatrix dv = xt::zeros<double>({size, 3 * count});
    std::vector<double> potential(n);
    fixed_potential(*this, frame, gamma, hardness, last_dq_, column, potential, dv);
    RealMatrix chi = RealMatrix::from_shape({size, size});
    RealMatrix rhs = xt::zeros<double>({size, 3 * count});
    auto project = [&](const auto& pairs, const std::vector<int>& first, const RealMatrix& h0, const RealMatrix& s) {
        std::vector<double> shift(first.back());
        for (int a = 0; a < n; ++a)
            std::fill(shift.begin() + first[a], shift.begin() + first[a + 1], potential[a]);
        band_response(h0, s, first, shift, workspace_->pairs, derivatives(pairs, first, column), column, chi, rhs);
    };
    if (mio)
    {
        const std::vector<int> numbers(species.data(), species.data() + n);
        const internal::dftb2::MioSystem system(n, numbers.data(), x, y, z, frame.box);
        RealMatrix h0;
        RealMatrix s;
        internal::dftb2::build_h0_s(system, gamma, h0, s);
        project(internal::dftb2::MioPairs(system, gamma), system.first, h0, s);
    }
    else
    {
        // The assembler writes its workspace. Keep the accepted one read-only.
        DFTB2 scratch(sk_set_, boundary_, charge_);
        auto& w = *scratch.workspace_;
        w.prepare_spin(frame, false);
        for (int k = 0; k < 3; ++k)
        {
            for (int a = 0; a < n; ++a)
                w.coordinates_3ob[k][a] = xyz[k][a] * units::kAngstromInBohr;
        }
        w.assemble_3ob(nullptr, rows.list());
        project(internal::dftb2::ThreeObPairs(w.elements_3ob, w.spin_species, w.coordinates_3ob, nullptr, false,
                                              rows.list(), imported_set()),
                w.offsets_3ob, w.H0, w.S);
    }

    // dn = dn_band + chi (dV + gamma dn). The public charge is -dn.
    rhs += dot(chi, dv);
    RealMatrix lhs = dot(chi, kernel);
    for (int a = 0; a < n; ++a)
        lhs(a, a) -= 1.;
    const RealMatrix result = xt::linalg::solve(lhs, rhs);
    if (!std::ranges::all_of(result, [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("DFTB2: nonfinite charge response");
    return {result.data(), result.data() + result.size()};
}
} // namespace ATV::cpu::semiempirical
