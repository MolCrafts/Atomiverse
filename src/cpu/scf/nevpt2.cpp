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
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include "atomiverse/cpu/scf/internal/nevpt2_pack.h"

namespace ATV {
namespace cpu {
namespace scf {

NEVPT2Result nevpt2_energy(CasscfCycle& cycle) {
    const auto& ints = cycle.ints;
    const int ncas = cycle.ncas;
    if (cycle.ncore + ncas < cycle.n_mo)
        cycle.g_mo = ao2mo_full(ints.ERI, cycle.C, cycle.n_mo);
    const double correction =
        internal::nevpt2_correction(cycle.h_mo, cycle.g_mo, cycle.ci.ground,
                                    cycle.ncore, ncas, ints.V_nuc, cycle.C);
    return {cycle.e_cas + correction,
            correction,
            cycle.e_cas,
            ncas,
            cycle.nelecas,
            cycle.ncore,
            cycle.n_mo - cycle.ncore - ncas,
            true};
}

} // namespace scf
} // namespace cpu
} // namespace ATV
