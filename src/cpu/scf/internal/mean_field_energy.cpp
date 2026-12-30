/// @file cpu/scf/internal/mean_field_energy.cpp
/// @brief Mean-field energy at the density used to build the Hamiltonian.

#include "atomiverse/cpu/scf/internal/mean_field_energy.h"

#include "energy_sum.h"

namespace ATV::cpu::scf::internal
{

MeanFieldEnergy mean_field_energy_at_density(bool restricted, bool is_hf, const RealMatrix& Hcore,
                                             const RealMatrix& F_alpha, const RealMatrix& F_beta, const RealMatrix& J,
                                             const RealMatrix& P_alpha, const RealMatrix& P_beta, double e_xc_grid,
                                             double e_exact_exchange, double v_nuc, double e_solvent,
                                             double e_pcm_fock_half)
{
    if (restricted && !is_hf)
    {
        EnergySum core;
        EnergySum coulomb;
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

    // The traces of both spins cancel to a small remainder. Summation noise
    // can exceed the SCF energy threshold without compensation.
    EnergySum core;
    core.add_products(Hcore.data(), P_alpha.data(), P_alpha.size());
    if (!restricted)
    {
        core.add_products(Hcore.data(), P_beta.data(), P_beta.size());
    }
    const double one = core.value();

    if (!is_hf)
    {
        EnergySum twice_coulomb;
        twice_coulomb.add_products(J.data(), P_alpha.data(), P_alpha.size());
        twice_coulomb.add_products(J.data(), P_beta.data(), P_beta.size());
        const double coulomb = 0.5 * twice_coulomb.value();
        // KS does not use the Fock half-trace, so add the full solvent term.
        const double total = one + coulomb + e_exact_exchange + e_xc_grid + v_nuc + e_solvent;
        return {total, one, coulomb};
    }

    core.add_products(F_alpha.data(), P_alpha.data(), P_alpha.size());
    if (!restricted)
    {
        core.add_products(F_beta.data(), P_beta.data(), P_beta.size());
    }
    return {0.5 * core.value() + v_nuc - e_pcm_fock_half + e_solvent, one, 0.0};
}

} // namespace ATV::cpu::scf::internal
