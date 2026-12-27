/// @file cpu/scf/internal/mean_field_energy.cpp
/// @brief Mean-field energy at the input density of a Fock build.

#include "atomiverse/cpu/scf/internal/mean_field_energy.h"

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
    double E_total;
    double E_one = 0, E_J = 0;

    if (restricted && is_hf) {
        E_total = double(0.5) * xt::sum((Hcore + F_alpha) * P_alpha)() + v_nuc
                  - e_pcm_fock_half + e_solvent;
        E_one = xt::sum(Hcore * P_alpha)();
    } else if (restricted) {
        // Accumulate long AO traces in extended precision so roundoff
        // in the individual terms does not swamp the SCF energy change.
        E_one = xt::sum<long double>(Hcore * P_alpha)();
        E_J = double(0.5) * xt::sum<long double>(J * P_alpha)();
        // e_exact_exchange = alpha_hf * E_K, nonzero only for a KS global
        // hybrid (B3LYP / PBE0); zero for pure KS.
        // KS energy does not use F, so add ΔG_el directly (no half-trace peel).
        E_total =
            E_one + E_J + e_exact_exchange + e_xc_grid + v_nuc + e_solvent;
    } else if (is_hf) {
        E_total = double(0.5)
                      * (xt::sum((Hcore + F_alpha) * P_alpha)()
                         + xt::sum((Hcore + F_beta) * P_beta)())
                  + v_nuc - e_pcm_fock_half + e_solvent;
        E_one = xt::sum(Hcore * P_alpha)() + xt::sum(Hcore * P_beta)();
    } else {
        RealMatrix P_total = P_alpha + P_beta;
        E_one = xt::sum<long double>(Hcore * P_alpha)()
                + xt::sum<long double>(Hcore * P_beta)();
        E_J = double(0.5) * xt::sum<long double>(J * P_total)();
        // e_exact_exchange nonzero only for a UKS global hybrid.
        E_total =
            E_one + E_J + e_exact_exchange + e_xc_grid + v_nuc + e_solvent;
    }

    return MeanFieldEnergy{E_total, E_one, E_J};
}

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
