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
    if (!is_hf) {
        // Keep the traces in extended precision until the large one-electron
        // and Coulomb terms cancel. Rounding each to double first can cost
        // an entire SCF energy tolerance on a large molecule.
        long double one = xt::sum<long double>(Hcore * P_alpha)();
        if (!restricted)
            one += xt::sum<long double>(Hcore * P_beta)();
        const long double coulomb =
            0.5L
            * (restricted ? xt::sum<long double>(J * P_alpha)()
                          : xt::sum<long double>(J * (P_alpha + P_beta))());
        // KS does not use the Fock half-trace, so add the full solvent term.
        const double total =
            one + coulomb + e_exact_exchange + e_xc_grid + v_nuc + e_solvent;
        return {total, static_cast<double>(one), static_cast<double>(coulomb)};
    }

    double E_total, E_one;
    if (restricted) {
        E_total = double(0.5) * xt::sum((Hcore + F_alpha) * P_alpha)() + v_nuc
                  - e_pcm_fock_half + e_solvent;
        E_one = xt::sum(Hcore * P_alpha)();
    } else {
        E_total = double(0.5)
                      * (xt::sum((Hcore + F_alpha) * P_alpha)()
                         + xt::sum((Hcore + F_beta) * P_beta)())
                  + v_nuc - e_pcm_fock_half + e_solvent;
        E_one = xt::sum(Hcore * P_alpha)() + xt::sum(Hcore * P_beta)();
    }
    return {E_total, E_one, 0.0};
}

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
