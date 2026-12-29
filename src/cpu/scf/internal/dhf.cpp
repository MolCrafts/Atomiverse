/// @file cpu/scf/internal/dhf.cpp
/// @brief Dirac–Hartree–Fock for l ≤ 1.
///
/// The j-coefficients are tabulated for l = 0 and l = 1. (SS|SS) is omitted: on
/// H2 it changes the total by ~1e-11 Ha. No Gaunt or Breit term. This
/// translation unit does not decide convergence.

#include "atomiverse/cpu/scf/internal/dhf.h"

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/scf/internal/dhf_attraction.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "energy_sum.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using linalg::c_dagger_mul;
using linalg::c_mul;
using CMat = ComplexMatrix;
std::vector<double> occupy(const std::vector<double>& eps, int n_elec, double c)
{
    const int n4 = static_cast<int>(eps.size());
    const int n2 = n4 / 2;
    std::vector<double> occ(static_cast<std::size_t>(n4), 0.0);
    const double cut = -1.999 * c * c;
    if (eps[static_cast<std::size_t>(n2)] > cut)
    {
        if (n2 + n_elec > n4)
        {
            throw std::runtime_error("DHF::calc_energy: electron count does "
                                     "not fit in the positive-energy "
                                     "spinors");
        }
        for (int i = 0; i < n_elec; ++i)
            occ[static_cast<std::size_t>(n2) + i] = 1.0;
        return occ;
    }
    std::vector<int> pos;
    for (int i = 0; i < n4; ++i)
    {
        if (eps[static_cast<std::size_t>(i)] > cut)
            pos.push_back(i);
    }
    if (static_cast<int>(pos.size()) <= n_elec)
    {
        throw std::runtime_error("DHF::calc_energy: variational collapse left too few "
                                 "positive-energy states");
    }
    const double lumo = eps[static_cast<std::size_t>(pos[static_cast<std::size_t>(n_elec)])];
    for (int i = 0; i < n4; ++i)
    {
        const double e = eps[static_cast<std::size_t>(i)];
        if (e > cut && e < lumo)
            occ[static_cast<std::size_t>(i)] = 1.0;
    }
    return occ;
}

} // namespace

DhfCycle::DhfCycle(const Frame& frame, BasisSet basis, int charge, const std::map<int, double>& exponents,
                   bool check_gradient)
    : measure_gradient(check_gradient)
{
    IntegralWorkspace pack{frame, basis, charge, false};
    auto u = dhf_spinors(pack.view());
    n2 = 2 * pack.n_basis;
    const auto [Vs, Ws] = dhf_attraction(pack.view(), u, exponents);
    const auto Ts = c_dagger_mul(u, c_mul(block_diag_real(pack.T), u));
    const auto Ss = c_dagger_mul(u, c_mul(block_diag_real(pack.S), u));
    c = kLightSpeedAU;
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
    density();
    jk = std::make_unique<DhfJK>(pack.view(), std::move(u));
}

void DhfCycle::fock()
{
    const auto [j, k] = jk->compute(P);
    const CMat v = j - k;
    // A long naive trace can lose more than the energy gate between
    // successive iterates. Hermiticity makes P_ji = conj(P_ij).
    EnergySum total;
    total.add(v_nuc);
    for (std::size_t i = 0; i < P.size(); ++i)
        total.add(std::real((H.data()[i] + .5 * v.data()[i]) * std::conj(P.data()[i])));
    energy = total.value();
    F = H + v;
    hermitize(F);
    if (measure_gradient)
    {
        const auto coupling = c_dagger_mul(orbitals.V, c_mul(F, occupied));
        double sum = 0;
        for (int i = 0; i < 2 * n2; ++i)
        {
            if (occupations[i] != 0)
                continue;
            for (int a = 0; a < n_elec; ++a)
                sum += std::norm(coupling(i, a));
        }
        gradient = std::sqrt(sum);
    }
}

void DhfCycle::mix()
{
    // CDIIS commutator in the orthonormal core basis. P = Cocc Cocc†.
    const auto left = c_dagger_mul(orth, c_mul(F, occupied));
    const auto right = c_dagger_mul(orth, c_mul(S4, occupied));
    const auto fps = c_mul(left, adjoint(right));
    F = diis.next(F, fps - adjoint(fps));
}

void DhfCycle::diagonalize()
{
    auto transformed = c_dagger_mul(orth, c_mul(F, orth));
    hermitize(transformed);
    CMat vectors;
    linalg::eigh_hermitian(transformed, orbitals.w, vectors);
    orbitals.V = c_mul(orth, vectors);
}

void DhfCycle::density()
{
    occupations = occupy(orbitals.w, n_elec, c);
    occupied = zeros(2 * n2, n_elec);
    int column = 0;
    for (int k = 0; k < 2 * n2; ++k)
    {
        if (occupations[k] == 0)
            continue;
        for (int i = 0; i < 2 * n2; ++i)
            occupied(i, column) = orbitals.V(i, k);
        ++column;
    }
    if (column != n_elec)
        throw std::runtime_error("DHF: incomplete positive-energy occupation");
    P = c_mul(occupied, adjoint(occupied));
    hermitize(P);
}

double DhfCycle::delta()
{
    const double d = have_previous ? std::abs(energy - previous) : std::numeric_limits<double>::infinity();
    previous = energy;
    have_previous = true;
    return d;
}

} // namespace ATV::cpu::scf::internal
