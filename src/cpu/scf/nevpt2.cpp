/// @file cpu/scf/nevpt2.cpp
/// @brief Strongly contracted NEVPT2 on a closed-shell CASSCF reference.
///
/// Angeli, Cimiraglia, Evangelisti, Leininger, Malrieu, J. Chem. Phys. **114**,
/// 10252 (2001); Angeli, Cimiraglia, Malrieu, J. Chem. Phys. **117**, 9138
/// (2002). Product path matches PySCF `mrpt.NEVPT(mc).kernel()`.
///
/// The eight SC perturber classes are:
///   Sr, Si, Sij, Srs, Sir, Sijr, Srsi, Sijrs
/// (see PySCF `pyscf.mrpt.nevpt2`). Each class contracts ERIs with active-space
/// RDMs and Dyall denominators. When the inactive core and external virtual
/// spaces are both empty (full-valence CAS spanning all MOs), every class has
/// a vanishing index range and the PT2 correction is identically zero.

#include "atomiverse/cpu/scf/nevpt2.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_pack.h"
#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include "atomiverse/cpu/scf/internal/nevpt2_pack.h"

#include <stdexcept>
#include <string>

namespace ATV {
namespace cpu {
namespace scf {

NEVPT2Result nevpt2_energy(const internal::IntegralView& ints,
                           const SlaterDeterminant& det, double e_scf_ha,
                           int ncas, int nelecas, double energy_tol,
                           double orb_tol, int max_macro) {
    CasscfCycle cycle(ints, det, e_scf_ha, ncas, nelecas);
    const auto start = LogClock::now();
    if (cycle.n_mo > 64)
        throw std::invalid_argument(
            "NEVPT2: determinant strings support at most 64 spatial orbitals");
    const auto cas = casscf_energy(cycle, energy_tol, orb_tol, max_macro);
    if (!cas.converged)
        throw std::runtime_error("NEVPT2: CASSCF reference did not converge in "
                                 + std::to_string(max_macro) + " iterations");
    const auto pt2 = LogClock::now();
    if (cycle.ncore + ncas < cycle.n_mo)
        cycle.g_mo = ao2mo_full(ints.ERI, cycle.C, cycle.n_mo);
    const double correction =
        internal::nevpt2_correction(cycle.h_mo, cycle.g_mo, cycle.ci,
                                    cycle.ncore, ncas, ints.V_nuc, cycle.C);
    ATV_INFO("[nevpt2] macro={} gradient={:.3e} casscf_ms={:.3f} pt2_ms={:.3f}",
             cas.iterations, cycle.residual(), elapsed_ms(start, pt2),
             elapsed_ms(pt2));
    return {cas.e_casscf + correction,
            correction,
            cas.e_casscf,
            ncas,
            nelecas,
            cycle.ncore,
            cycle.n_mo - cycle.ncore - ncas,
            true};
}

} // namespace scf
} // namespace cpu
} // namespace ATV
