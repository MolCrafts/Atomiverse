/// @file cpu/potentials/dihedral_charmm.cpp
/// @brief CPU DihedralCharmm — V = K(1 + cos(nφ − δ)).

#include "atomiverse/cpu/potentials/dihedral_charmm.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cpu {

DihedralCharmm::DihedralCharmm(std::vector<double> K, std::vector<int> n,
                               std::vector<double> delta)
    : set_(charmm_torsion_terms(K, n, delta),
           md::PeriodicTorsionSet::Topology::Dihedral, "DihedralCharmm") {}

void DihedralCharmm::build(const BuildContext& ctx) {
    // LAMMPS DihedralCharmm::init_style: the dihedral's 1-4 terms belong
    // with the pair, so both must sit on one rRESPA level.
    if (const auto* respa = ctx.runtime.md.respa)
        if (respa->level(ATV::md::RespaTerm::dihedral)
            != respa->level(ATV::md::RespaTerm::pair))
            throw std::invalid_argument(
                "Dihedral style charmm must be set to same r-RESPA level as "
                "'pair'");
    set_.build(ctx);
}

void DihedralCharmm::compute(const LaunchContext& ctx) { set_.compute(ctx); }

void DihedralCharmm::destroy(const DestroyContext& /*ctx*/) { set_.destroy(); }

} // namespace cpu
} // namespace ATV
