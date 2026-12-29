/// @file cpu/potentials/dihedral_fourier.cpp
/// @brief CPU DihedralFourier — V = Σ_m K_m (1 + cos(n_m φ − δ_m)).
///
/// The loop is the shared `md::PeriodicTorsionSet`.

#include "atomiverse/cpu/potentials/dihedral_fourier.h"

namespace ATV::cpu
{

DihedralFourier::DihedralFourier(const std::vector<std::vector<TorsionTerm>>& terms)
    : set_(terms, md::PeriodicTorsionSet::Topology::Dihedral, "DihedralFourier")
{
}

void DihedralFourier::build(const BuildContext& ctx) { set_.build(ctx); }

void DihedralFourier::compute(const LaunchContext& ctx) { set_.compute(ctx); }

void DihedralFourier::destroy(const DestroyContext& /*ctx*/) { set_.destroy(); }

} // namespace ATV::cpu
