/// @file cpu/scf/qd_nevpt2.cpp
/// @brief Hermitian strongly contracted QD-NEVPT2, Angeli et al., J. Chem. Phys. 121, 4043 (2004).
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include "atomiverse/cpu/scf/internal/nevpt2_pack.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf
{
void internal::add_dyall_pattern(xt::xtensor<double, 2>& correction, std::span<const double> energies, double shift,
                                 std::span<const double> gram, std::span<double> moments)
{
    const auto n = energies.size();
    for (std::size_t i = 0; i < n; ++i)
    {
        // The sector matrix subtracts the same E* from every diagonal.
        const double norm = gram[i * n + i];
        if (!std::isfinite(norm))
            throw std::runtime_error("NEVPT2: nonfinite perturber norm");
        if (norm <= 1e-14)
        {
            moments[i] = 0;
            continue;
        }
        const double gap = shift + moments[i] / norm + (energies.front() - energies[i]);
        if (!std::isfinite(gap) || gap == 0)
            throw std::runtime_error("NEVPT2: singular Dyall denominator");
        moments[i] = 1 / gap;
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
            correction(i, j) -= 0.5 * gram[i * n + j] * (moments[i] + moments[j]);
    }
}

QDNEVPT2Result qd_nevpt2_energy(const CasscfCycle& cycle)
{
    QDNEVPT2Result result;
    auto& energies = result.root_energies;
    const auto& ci = cycle.ci;
    const auto dim = ci.ground.c.size();
    const auto count = static_cast<std::size_t>(
        std::count_if(cycle.weights.begin(), cycle.weights.end(), [](double w) { return w > 0; }));
    auto roots = xt::xtensor<double, 2>::from_shape({count, dim});
    for (std::size_t r = 0; r < cycle.weights.size(); ++r)
    {
        if (cycle.weights[r] == 0)
            continue;
        // A one-determinant solve does not overwrite the CI matrix with eigenvectors.
        const double* c = r == 0 ? ci.ground.c.data() : ci.matrix.data() + r * dim;
        std::copy_n(c, dim, roots.data() + energies.size() * dim);
        energies.push_back(cycle.root_energies[r]);
    }
    auto& h = result.effective_hamiltonian;
    h = internal::nevpt2_matrix(cycle.h_mo, cycle.first, ci.ground, cycle.ncore, cycle.ncas, cycle.ints.V_nuc, cycle.C,
                                !cycle.packed_eri.empty(), cycle.active_density, roots, energies);
    for (std::size_t i = 0; i < count; ++i)
    {
        h(i, i) += energies[i];
        for (std::size_t j = i + 1; j < count; ++j)
            h(j, i) = h(i, j);
    }
    const auto values = xt::linalg::eigvalsh(h);
    result.energies.assign(values.begin(), values.end());
    return result;
}
} // namespace ATV::cpu::scf
