/// @file cpu/scf/internal/mean_field_energy.cpp
/// @brief Mean-field energy at the density used to build the Hamiltonian.

#include "atomiverse/cpu/scf/internal/mean_field_energy.h"

#include "energy_sum.h"

#include <xtensor/core/xmath.hpp>
#include <xtensor/reducers/xreducer.hpp>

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

    if (!is_hf)
    {
        // Unrestricted KS keeps separate extended-precision spin traces.
        long double one_trace = xt::sum<long double>(Hcore * P_alpha)();
        one_trace += xt::sum<long double>(Hcore * P_beta)();
        const auto one = static_cast<double>(one_trace);
        const auto coulomb = static_cast<double>(0.5L * xt::sum<long double>(J * (P_alpha + P_beta))());
        // KS does not use the Fock half-trace, so add the full solvent term.
        const double total = one + coulomb + e_exact_exchange + e_xc_grid + v_nuc + e_solvent;
        return {total, one, coulomb};
    }

    double E_total = 0.0;
    double E_one = 0.0;
    if (restricted)
    {
        E_total = 0.5 * static_cast<double>(xt::sum<long double>((Hcore + F_alpha) * P_alpha)()) + v_nuc -
                  e_pcm_fock_half + e_solvent;
        E_one = xt::sum(Hcore * P_alpha)();
    }
    else
    {
        // Keep both spin traces in extended precision until after cancellation.
        // Otherwise summation noise can exceed the SCF energy threshold.
        const long double trace =
            xt::sum<long double>((Hcore + F_alpha) * P_alpha)() + xt::sum<long double>((Hcore + F_beta) * P_beta)();
        E_total = static_cast<double>(0.5L * trace + v_nuc - e_pcm_fock_half + e_solvent);
        E_one = static_cast<double>(xt::sum<long double>(Hcore * P_alpha)() + xt::sum<long double>(Hcore * P_beta)());
    }
    return {E_total, E_one, 0.0};
}

} // namespace ATV::cpu::scf::internal
