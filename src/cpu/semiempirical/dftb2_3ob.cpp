/// @file src/cpu/semiempirical/dftb2_3ob.cpp
/// @brief One DFTB2 evaluation with the 3ob tables or imported Slater-Koster files.
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/runtime.h"

namespace ATV::cpu::semiempirical
{

double DFTB2::Workspace::launch_3ob(const cpu::Frame& f, bool with_forces, bool with_stress, const double* guess,
                                    const internal::dftb2::ScfOutput& out, Runtime* host,
                                    const internal::DftbImages* images, const PairList* molecule)
{
    const auto& method = *owner;
    const int n_at = f.nlocal();
    const int unpaired = method.multiplicity_ - 1;
    const auto& first = offsets_3ob;
    const std::array xyz{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    for (int k = 0; k < 3; ++k)
    {
        for (int a = 0; a < n_at; ++a)
            coordinates_3ob[k][a] = xyz[k][a] * units::kAngstromInBohr;
    }
    if (method.molecular_scc_rows() && (!molecule || molecule->inum != n_at))
        throw std::runtime_error("DFTB2: register a full NeighborList covering the entire molecule");

    std::vector<double> valence(n_at);
    std::vector<double> hardness(n_at);
    for (int a = 0; a < n_at; ++a)
    {
        valence[a] = elements_3ob[a]->n_val;
        hardness[a] = elements_3ob[a]->hubbard_u * units::kHartreeInEv;
    }
    prepare_scf_basis(first, valence, unpaired > 0);
    const double repulsive = assemble_3ob(images, molecule);
    std::array<std::vector<double>, 3> angstrom;
    for (int k = 0; k < 3; ++k)
        angstrom[k].assign(xyz[k].data(), xyz[k].data() + n_at);
    const auto& [x, y, z] = angstrom;
    std::optional<internal::GammaLattice> cluster;
    if (gamma_3ob)
    {
        gamma_3ob->refresh_points(x.data(), y.data(), z.data(), images->box(), images);
    }
    else
    {
        const Box open;
        cluster.emplace(n_at, hardness.data(), x.data(), y.data(), z.data(), open, false, 1., 0.5);
    }
    const auto& gamma = gamma_3ob ? *gamma_3ob : *cluster;

    std::optional<GammaSpace> real;
    std::optional<PackedBlochSpace> bloch;
    internal::dftb2::ScfOrbitals* orbitals = nullptr;
    if (mesh_3ob)
    {
        orbitals = &bloch.emplace(*mesh_3ob, first.back(), periodic_filling ? &*periodic_filling : nullptr);
    }
    else
    {
        orbitals = &real.emplace(*this, internal::dftb2::Occupancy{pairs, pairs - unpaired, unpaired > 0});
    }
    Scf scf(*this, *orbitals, gamma, xyz[0].data(), xyz[1].data(), xyz[2].data(), images);
    const auto outcome = scf.run({method.tol(), method.max_iter(), method.mix_beta()}, guess, host);
    out.terms.repulsive = repulsive;
    const double energy = scf.energy(out.terms) + repulsive;
    out.residual = outcome.residual;
    out.iterations = outcome.iterations;
    store_populations(false, out.dq, out.spin);
    if (host == nullptr && gamma_3ob)
        freeze_bands(f, *gamma_3ob);

    if (with_forces || with_stress)
    {
        std::array<double, 6> strain{};
        const internal::dftb2::ThreeObPairs bonds(elements_3ob, spin_species, coordinates_3ob, images,
                                                  mesh_3ob.has_value(), molecule, method.imported_set());
        scf.add_gradient(bonds, {with_forces ? &force : nullptr, with_stress ? strain.data() : nullptr});
        if (with_stress)
            out.stress = stress_of(strain, f.box);
    }
    return energy;
}

} // namespace ATV::cpu::semiempirical
