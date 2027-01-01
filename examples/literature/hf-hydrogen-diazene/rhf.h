#pragma once
// Restricted singlet curves from Science 369, 1084 (2020), Supplement J.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <stdexcept>

#include <xtensor/views/xview.hpp>

#include "../../cpp/molecules.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/pulay.h"
#include "atomiverse/cpu/linalg/pulay_coefficients.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "geometries.h"

namespace curves
{
using namespace ATV::cpu;
using namespace ATV::cpu::scf;
using linalg::RealMatrix;
using xt::transpose;
using xt::linalg::dot;
constexpr auto alpha = SlaterDeterminant::Spin::alpha;
constexpr double energy_tol = 1e-11;
constexpr double residual_tol = 1e-8;
constexpr int max_cycles = 300;
constexpr std::size_t history = 8;

struct Result
{
    double total;
    int cycles;
    double residual;
    double gap;
    RealMatrix density;
    double offset = 0;
    double active = 0;
    RealMatrix core;
    std::array<double, 2> levels{};
};

inline Result all_electron(const Frame& frame)
{
    RHF hf{BasisSet::STO3G, 0, energy_tol, max_cycles};
    hf.set_threads(1);
    hf.set_convergence(energy_tol, residual_tol);
    hf.set_diis(history, 1);
    hf.calc_energy(frame);
    if (!hf.converged())
        throw std::runtime_error("All-electron RHF did not converge");
    const auto& det = hf.determinant();
    const auto& eps = det.orbital_energies(alpha);
    const auto occupied = det.n_electrons(alpha);
    return {hf.energy(), hf.iterations(), hf.diis_error(), eps(occupied) - eps(occupied - 1), det.density_total(), 0, 0,
            {}};
}

// An unmixed update diagonalizes F(P) C = S C eps. With a complete C,
// F(P) = (SC) diag(eps) (SC)^T. Its energy is evaluated at the input P.
inline RealMatrix physical_fock(RHF& step, const Frame& frame, const RealMatrix& s, const RealMatrix& p)
{
    SCFInitialGuess guess;
    guess.has_alpha = true;
    guess.P_alpha = p;
    step.calc_energy(frame, &guess);
    const auto& det = step.determinant();
    const auto& eps = det.orbital_energies(alpha);
    if (step.iterations() != 1 || eps.size() != s.shape(0))
        throw std::runtime_error("Expected one full-rank RHF update");
    const RealMatrix sc = dot(s, det.coefficients(alpha));
    const RealMatrix weighted = sc * eps;
    return dot(weighted, transpose(sc));
}

struct Iteration
{
    RealMatrix fock;
    RealMatrix error;
};

// Keep the newest independent Pulay history. A singular solve drops the oldest pair.
inline RealMatrix extrapolate(std::deque<Iteration>& pairs)
{
    if (pairs.size() > history)
        pairs.pop_front();
    while (pairs.size() > 1)
    {
        const auto n = pairs.size();
        std::array<double, history * history> gram{};
        std::array<double, history> weights{};
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
                gram[i * n + j] = gram[j * n + i] = xt::sum(pairs[i].error * pairs[j].error)();
        }
        if (linalg::try_pulay_coefficients(gram.data(), static_cast<int>(n), weights.data()))
        {
            RealMatrix f = weights[0] * pairs[0].fock;
            for (std::size_t i = 1; i < n; ++i)
                f += weights[i] * pairs[i].fock;
            return f;
        }
        pairs.pop_front();
    }
    return pairs.front().fock;
}

inline Result frozen_space(const Frame& frame)
{
    RHF hf{BasisSet::STO3G, 0, energy_tol, 2};
    hf.set_threads(1);
    hf.set_diis(0);
    RealMatrix s;
    const auto start = hf.initial_density(frame, &s);
    SCFInitialGuess guess;
    guess.has_alpha = true;
    guess.P_alpha = start;
    hf.calc_energy(frame, &guess);
    const auto& eps = hf.determinant().orbital_energies(alpha);
    if (hf.iterations() != 2 || hf.converged() || eps.size() != 12 || !std::ranges::is_sorted(eps))
        throw std::runtime_error("Expected two unmixed canonical updates with 12 ordered levels");
    const auto& c = hf.determinant().coefficients(alpha);
    const RealMatrix pc = linalg::build_density_matrix(c, 2, 12, 2);
    const RealMatrix a = xt::view(c, xt::all(), xt::range(2, 12));
    const RealMatrix identity = xt::eye<double>(10);
    RealMatrix d = linalg::build_density_matrix(identity, 6, 10, 2);
    RHF step{BasisSet::STO3G, 0, energy_tol, 1};
    step.set_threads(1);
    step.set_diis(0);
    const RealMatrix fc = physical_fock(step, frame, s, pc);
    const RealMatrix h = dot(transpose(a), dot(fc, a));
    const double offset = step.energy();
    std::deque<Iteration> pairs;
    double previous = offset;
    for (int cycle = 0; cycle <= max_cycles; ++cycle)
    {
        // Contract in AO space first. This gives exactly the active Fock
        // without forming a second four-index tensor.
        const RealMatrix p = pc + dot(a, dot(d, transpose(a)));
        const RealMatrix f = dot(transpose(a), dot(physical_fock(step, frame, s, p), a));
        const double active = 0.5 * xt::sum(d * (h + f))();
        const double total = offset + active;
        const RealMatrix error = linalg::diis_error(f, d, identity, identity);
        const double residual = xt::norm_l2(error)();
        if (!(std::abs(total - step.energy()) < 1e-9))
            throw std::runtime_error("AO and frozen-space energies disagree");
        if (cycle > 0 && std::abs(total - previous) < energy_tol && residual < residual_tol)
        {
            const auto levels = linalg::diagonalize_fock(f, identity).first;
            return {total, cycle, residual, levels(6) - levels(5), p, offset, active, pc, {eps(0), eps(1)}};
        }
        previous = total;
        if (cycle > 0)
            pairs.push_back({f, error});
        const auto orbitals = linalg::diagonalize_fock(cycle == 0 ? f : extrapolate(pairs), identity).second;
        d = linalg::build_density_matrix(orbitals, 6, 10, 2);
    }
    throw std::runtime_error("Frozen-core RHF did not converge");
}

template <std::size_t N>
std::array<examples::Atom, N> chain(double spacing)
{
    std::array<examples::Atom, N> atoms{};
    for (std::size_t i = 0; i < N; ++i)
        atoms[i] = {1, 1.008, 0, 0, (static_cast<double>(i) - 0.5 * (N - 1)) * spacing};
    return atoms;
}

inline std::array<examples::Atom, 4> molecule_atoms(const Geometry& row)
{
    std::array<examples::Atom, 4> atoms{};
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        const bool hydrogen = i == 0 || i == 3;
        atoms[i] = {hydrogen ? 1 : 7, hydrogen ? 1.008 : 14.007, row.xyz[3 * i], row.xyz[3 * i + 1],
                    row.xyz[3 * i + 2]};
    }
    return atoms;
}
} // namespace curves
