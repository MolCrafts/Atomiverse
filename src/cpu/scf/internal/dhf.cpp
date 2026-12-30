/// @file cpu/scf/internal/dhf.cpp
/// @brief Dirac–Hartree–Fock for l ≤ 1.
///
/// Point nuclei use all Coulomb blocks unless Gaunt is enabled.
/// Gaussian nuclei and Gaunt energies omit (SS|SS).

#include "atomiverse/cpu/scf/internal/dhf.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/internal/dhf_attraction.h"
#include "atomiverse/cpu/scf/internal/dhf_gradient.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "energy_sum.h"

namespace ATV::cpu::scf::internal
{
using linalg::c_dagger_mul;
using linalg::c_mul;

DhfCycle::DhfCycle(const Frame& frame, BasisSet basis, int charge, const std::map<int, double>& exponents, bool forces,
                   bool gaunt)
    : pack(frame, basis, charge, false, {}, {}, false, true)
{
    auto u = dhf_spinors(pack.view());
    n2 = 2 * pack.n_basis;
    const auto [Vs, Ws] = dhf_attraction(pack.view(), u, exponents);
    const auto Ts = c_dagger_mul(u, c_mul(block_diag_real(pack.T), u));
    const auto Ss = c_dagger_mul(u, c_mul(block_diag_real(pack.S), u));
    constexpr double c = kLightSpeedAU;
    const double inv_4c2 = 0.25 / (c * c);
    const double inv_2c2 = 0.5 / (c * c);
    const int n4 = n2 * 2;
    H = zeros(n4, n4);
    S4 = zeros(n4, n4);
    for (int i = 0; i < n2; ++i)
    {
        for (int j = 0; j < n2; ++j)
        {
            H(i, j) = Vs(i, j);
            H(i, n2 + j) = Ts(i, j);
            H(n2 + i, j) = Ts(i, j);
            H(n2 + i, n2 + j) = Ws(i, j) * inv_4c2 - Ts(i, j);
            S4(i, j) = Ss(i, j);
            S4(n2 + i, n2 + j) = Ts(i, j) * inv_2c2;
        }
    }
    hermitize(H);
    hermitize(S4);

    n_elec = pack.n_electrons;
    if (n_elec <= 0 || n_elec > n2)
        throw std::invalid_argument("DHF: electron count must be positive and fit the positive-energy spinors");
    v_nuc = pack.V_nuc;
    // The full core spinors form a fixed S4-orthonormal basis. Avoid a
    // second diagonalization of the same metric on every iteration.
    orbitals = eigh_generalized(H, S4, 1e-9);
    orth = orbitals.V;
    P.resize(H.shape());
    F.resize(H.shape());
    if (forces)
    {
        tested_p.resize(H.shape());
        tested_f.resize(H.shape());
    }
    diis.reset(n4);
    fps.resize(H.shape());
    transformed.resize(H.shape());
    occupied.resize({static_cast<std::size_t>(n4), static_cast<std::size_t>(n_elec)});
    f_occ.resize(occupied.shape());
    left.resize(occupied.shape());
    right.resize(occupied.shape());
    density();
    using Interaction = DhfJK::Interaction;
    const auto coulomb = exponents.empty() ? Interaction::FullCoulomb : Interaction::SSLL;
    jk = std::make_unique<DhfJK>(pack.view(), std::move(u), gaunt ? Interaction::SSLLGaunt : coulomb);
}

void DhfCycle::build_fock(const ComplexMatrix& density)
{
    if (density.shape() != H.shape())
        throw std::invalid_argument("DHF: density shape must match the four-component Hamiltonian");
    const auto& [j, k] = jk->compute(density);
    // A long naive trace can lose more than the energy gate between
    // successive iterates. Hermiticity makes P_ji = conj(P_ij).
    EnergySum total;
    total.add(v_nuc);
    for (std::size_t i = 0; i < density.size(); ++i)
    {
        const auto v = j.data()[i] - k.data()[i];
        total.add(std::real((H.data()[i] + .5 * v) * std::conj(density.data()[i])));
        F.data()[i] = H.data()[i] + v;
    }
    energy_ = total.value();
    hermitize(F);
    if (tested_p.size())
    {
        std::ranges::copy(density, tested_p.begin());
        std::ranges::copy(F, tested_f.begin());
    }
}

void DhfCycle::fock()
{
    build_fock(P);
    // Both the residual and the following CDIIS step need F Cocc.
    spinor_product(f_occ, F, occupied);
    spinor_product(left, orbitals.V, f_occ, 'C');
    double sum = 0;
    for (int i = 0; i < 2 * n2; ++i)
    {
        if (i >= first_occupied && i < first_occupied + n_elec)
            continue;
        for (int a = 0; a < n_elec; ++a)
            sum += std::norm(left(i, a));
    }
    gradient_ = std::sqrt(sum);
}

RealMatrix DhfCycle::nuclear_gradient() const
{
    // At stationarity PFP = Cocc εocc Cocc†, even after occupied rotations.
    const auto q = c_mul(c_mul(tested_p, tested_f), tested_p);
    const DhfGradient g(pack.view(), tested_p, q);
    return g.core + g.coulomb_exchange + g.nuclear - g.metric;
}

void DhfCycle::mix()
{
    // CDIIS commutator in the orthonormal core basis. P = Cocc Cocc†.
    spinor_product(left, orth, f_occ, 'C');
    spinor_product(f_occ, S4, occupied);
    spinor_product(right, orth, f_occ, 'C');
    spinor_product(fps, left, right, 'N', 'C');
    for (int i = 0; i < 2 * n2; ++i)
    {
        for (int j = 0; j < 2 * n2; ++j)
            transformed(i, j) = fps(i, j) - std::conj(fps(j, i));
    }
    diis.next(F, transformed);
}

void DhfCycle::diagonalize()
{
    spinor_product(fps, F, orth);
    spinor_product(transformed, orth, fps, 'C');
    hermitize(transformed);
    linalg::eigh_hermitian(transformed, orbitals.w, fps);
    spinor_product(orbitals.V, orth, fps);
}

void DhfCycle::density()
{
    // Eigenvalues are sorted. Normally the upper half holds the positive
    // branch. If it crosses the cut, retain only states strictly below
    // the first unoccupied energy, rejecting an incomplete occupation.
    const auto& eps = orbitals.w;
    constexpr double cut = -1.999 * kLightSpeedAU * kLightSpeedAU;
    first_occupied = n2;
    if (eps[n2] <= cut)
    {
        first_occupied = static_cast<int>(std::ranges::upper_bound(eps, cut) - eps.begin());
        const int end = first_occupied + n_elec;
        if (end >= 2 * n2)
            throw std::runtime_error("DHF::calc_energy: variational collapse left too few positive-energy states");
        if (eps[end - 1] == eps[end])
            throw std::runtime_error("DHF: incomplete positive-energy occupation");
    }
    for (int i = 0; i < 2 * n2; ++i)
    {
        for (int a = 0; a < n_elec; ++a)
            occupied(i, a) = orbitals.V(i, first_occupied + a);
    }
    spinor_product(P, occupied, occupied, 'N', 'C');
    hermitize(P);
}

double DhfCycle::delta()
{
    const double d = have_previous ? std::abs(energy_ - previous) : std::numeric_limits<double>::infinity();
    previous = energy_;
    have_previous = true;
    return d;
}

} // namespace ATV::cpu::scf::internal
