/// @file src/cpu/semiempirical/dftb2_3ob_prepare.cpp
/// @brief Basis offsets, SCC storage and periodic mesh setup for 3ob DFTB2.
#include "dftb2_workspace.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{

void DFTB2::Workspace::prepare_mesh_3ob(const Box& box)
{
    if (owner->k_points_.is_gamma_only())
        return;
    const int n = offsets_3ob.back();
    const double reach = internal::DftbImages::bond_cutoff();
    if (!mesh_3ob || !mesh_3ob->fits(n, pairs, box, reach))
        mesh_3ob.emplace(n, pairs, electronic::sample_kpoints(owner->k_points_), box, reach);
}

void DFTB2::Workspace::prepare_3ob(const Frame& frame)
{
    const int n = frame.nlocal();
    const auto species = frame.span(kAtom_atomic_number);
    owner->mutable_charges_().reserve(n);
    elements_3ob.resize(n);
    offsets_3ob.resize(n + 1);
    for (auto& axis : coordinates_3ob)
        axis.resize(n);
    for (int a = 0; a < n; ++a)
    {
        elements_3ob[a] = &sk_element(species[a]);
        offsets_3ob[a + 1] = offsets_3ob[a] + elements_3ob[a]->n_ao;
    }
    const bool spin = owner->multiplicity_ > 1;
    prepare_gamma(n, offsets_3ob.back(), spin);
    if (owner->molecular_scc_rows())
        molecular_gamma.resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    mixer.reset(mix_in.size(), owner->mix_beta());
    owner->last_dq_.reserve(n);
    owner->last_spin_.reserve(n);
    for (auto& axis : force)
        axis.reserve(n);
    if (owner->boundary_ == DftbBoundary::lattice)
    {
        if (!(frame.box.volume() > 0) || !std::isfinite(frame.box.volume()) ||
            frame.box.periodic() != std::array{true, true, true})
            throw std::invalid_argument("DFTB2: ThreeOb needs a fully periodic cell of finite positive volume");
        if (!gamma_3ob || gamma_3ob->size() != n)
            gamma_3ob.emplace(n, owner->ewald_cutoff_, owner->ewald_accuracy_);
        for (int a = 0; a < n; ++a)
            dV[a] = elements_3ob[a]->hubbard_u * units::kHartreeInEv;
        const auto box = cell_in_angstrom(frame);
        gamma_3ob->prepare_screened(dV.data(), box);
        prepare_mesh_3ob(box);
        block_h.resize({8, 8});
        block_s.resize({8, 8});
    }
}

} // namespace ATV::cpu::semiempirical
