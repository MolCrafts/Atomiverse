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
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include "atomiverse/cpu/scf/internal/nevpt2_pack.h"

namespace ATV {
namespace cpu {
namespace scf {

NEVPT2Result nevpt2_energy(CasscfCycle& cycle) {
    const auto& ints = cycle.ints;
    const int ncas = cycle.ncas;
    // Only the converged PT2 step needs the full quarter transform.
    std::span<const double> first = cycle.first;
    std::vector<double> expanded;
    if (!cycle.packed_eri.empty() && (cycle.ncore || ncas != cycle.n_mo)) {
        const auto ao = cycle.C.shape(0);
        const auto rows = (cycle.ncore + ncas) * ao;
        expanded.resize(rows * ao * ao);
        cycle.unpack_pairs(first.data(), expanded.data(), rows);
        first = expanded;
    }
    const double correction =
        internal::nevpt2_correction(cycle.h_mo, first, cycle.ci.ground,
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
