/// @file cpu/scf/internal/mean_field_energy.cpp
/// @brief Mean-field energy at the density used to build the Hamiltonian.

#include "atomiverse/cpu/scf/internal/mean_field_energy.h"

#include "energy_sum.h"

#include <xtensor/core/xmath.hpp>
#include <xtensor/reducers/xreducer.hpp>

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

MeanFieldEnergy mean_field_energy_at_density(
    bool restricted, bool is_hf, const RealMatrix& Hcore,
    const RealMatrix& F_alpha, const RealMatrix& F_beta, const RealMatrix& J,
    const RealMatrix& P_alpha, const RealMatrix& P_beta, double e_xc_grid,
    double e_exact_exchange, double v_nuc, double e_solvent,
    double e_pcm_fock_half) {
    if (restricted && !is_hf) {
        EnergySum core, coulomb;
        core.add_products(Hcore.data(), P_alpha.data(), P_alpha.size());
        coulomb.add_products(J.data(), P_alpha.data(), P_alpha.size());
        const double one = core.value();
        const double repulsion = 0.5 * coulomb.value();
        core.add(repulsion);
        core.add(e_exact_exchange);
        core.add(e_xc_grid);
        core.add(v_nuc);
        core.add(e_solvent);
        return {core.value(), one, repulsion};
    }

    double E_one = xt::sum(Hcore * P_alpha)();
    if (!restricted)
        E_one += xt::sum(Hcore * P_beta)();

    if (is_hf) {
        double trace = xt::sum((Hcore + F_alpha) * P_alpha)();
        if (!restricted)
            trace += xt::sum((Hcore + F_beta) * P_beta)();
        return {0.5 * trace + v_nuc - e_pcm_fock_half + e_solvent, E_one, 0.0};
    }

    // KS uses J directly, so the solvent term needs no Fock correction.
    const double E_J = 0.5 * xt::sum(J * (P_alpha + P_beta))();
    return {E_one + E_J + e_exact_exchange + e_xc_grid + v_nuc + e_solvent,
            E_one, E_J};
}

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
