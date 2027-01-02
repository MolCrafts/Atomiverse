/// @file src/cpu/semiempirical/dftb2_mio_launch.cpp
/// @brief One DFTB2 evaluation with the mio tables.
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/driver/runtime.h"

namespace ATV::cpu::semiempirical
{
using internal::dftb2::build_gamma;
using internal::dftb2::MioPairs;
using internal::dftb2::MioSystem;
using internal::dftb2::resolve_occupancy;

internal::dftb2::MioSystem::MioSystem(int atoms, const int* numbers, const StorageReal* px, const StorageReal* py,
                                      const StorageReal* pz, const cpu::Box& cell, bool long_range,
                                      const internal::DftbImages* rows)
    : first(1, 0), species(numbers), x(px), y(py), z(pz), box(&cell), ob2(long_range), images(rows)
{
    elements.reserve(atoms);
    for (int a = 0; a < atoms; ++a)
    {
        elements.push_back(ob2 ? &ob2_row(numbers[a]) : &element_row(numbers[a]));
        first.push_back(first.back() + elements.back()->n_ao);
    }
}

double internal::dftb2::MioSystem::valence() const
{
    double sum = 0.;
    for (const auto* element : elements)
        sum += element->n_val;
    return sum;
}

void DFTB2::Workspace::prepare_mio(const MioSystem& system, bool spins)
{
    std::vector<double> valence;
    valence.reserve(system.elements.size());
    for (const auto* element : system.elements)
        valence.push_back(element->n_val);
    prepare_scf_basis(system.first, valence, spins);
}

double DFTB2::Workspace::launch_mio(const cpu::Frame& f, bool with_forces, bool with_stress, const double* guess,
                                    const internal::dftb2::ScfOutput& out, Runtime* host, const PairList* neighbors,
                                    const std::array<std::vector<StorageReal>, 3>* positions,
                                    const internal::DftbImages* images)
{
    const auto& method = *owner;
    const int n_at = f.nlocal();
    const bool periodic = method.boundary_ == DftbBoundary::lattice;
    // The SK and Ewald image bounds assume central-cell positions. Direct
    // calls can start many cells away. Keep the caller's image flags intact.
    const bool displaced = positions != nullptr;
    if (periodic && host == nullptr && !displaced)
    {
        copy_positions(f);
        positions = &probe_positions;
    }
    const MioSystem system(n_at, spin_species.data(), positions ? (*positions)[0].data() : f.span(kAtom_x).data(),
                           positions ? (*positions)[1].data() : f.span(kAtom_y).data(),
                           positions ? (*positions)[2].data() : f.span(kAtom_z).data(), f.box,
                           method.range_separation_.has_value(), images);
    const auto occupancy = resolve_occupancy(system.valence() - method.charge_, method.multiplicity_);
    pairs = occupancy.n_alpha;
    if (method.molecular_scc_rows() && !neighbors)
        throw std::invalid_argument("DFTB2: molecular SCC needs a full molecular NeighborList");
    const internal::GammaLattice gamma =
        neighbors ? internal::GammaLattice(charge_offsets, hubbard, system.x, system.y, system.z, *neighbors)
                  : build_gamma(system.elements, system.x, system.y, system.z, f.box, periodic, method.ewald_cutoff_,
                                method.ewald_accuracy_, images);
    prepare_mio(system, occupancy.unrestricted);
    const double repulsive = internal::dftb2::repulsive_energy(system, periodic, gamma.molecular_rows());
    const internal::dftb2::SccLimits limits{method.tol(), method.max_iter(), method.mix_beta()};
    const MioPairs bonds(system, gamma);

    // The Hamiltonian of a further potential on each atom, and its gradient.
    auto evaluate = [&](const double* start, const std::vector<double>* probe, auto&& accept,
                        const internal::dftb2::ScfGradient& gradient) {
        std::optional<GammaSpace> real;
        std::optional<BlochSpace> bloch;
        internal::dftb2::ScfOrbitals* orbitals = nullptr;
        if (method.k_points_.is_gamma_only())
        {
            prepare_gamma(n_at, system.orbitals(), occupancy.unrestricted);
            internal::dftb2::build_h0_s(system, periodic, H0, S, gamma.molecular_rows());
            orbitals = &real.emplace(*this, occupancy);
        }
        else
        {
            orbitals = &bloch.emplace(*this, system, gamma, method.k_points_, occupancy);
        }
        Scf scf(*this, *orbitals, gamma, system.x, system.y, system.z, images, probe);
        const auto outcome = scf.run(limits, start, host);
        accept(scf, outcome);
        if (gradient.force || gradient.strain)
            scf.add_gradient(bonds, gradient);
    };

    double energy = 0.;
    std::array<double, 6> strain{};
    evaluate(guess, nullptr,
             [&](Scf& scf, const SccOutcome& outcome) {
                 out.terms.repulsive = repulsive;
                 energy = scf.energy(out.terms) + repulsive;
                 owner->e_exchange_ = out.terms.exchange;
                 if (lc && pairs > 0 && pairs < system.orbitals())
                     owner->gap_ = eps(pairs) - eps(pairs - 1);
                 out.residual = outcome.residual;
                 out.iterations = outcome.iterations;
                 store_populations(displaced, out.dq, out.spin);
                 if (periodic && host == nullptr && !displaced && !method.onsite_)
                     freeze_bands(f, gamma);
             },
             {with_forces ? &force : nullptr, with_stress ? strain.data() : nullptr});

    if (with_stress && method.has_hubbard_u())
    {
        // For the stationary SCC energy with an extra λ v·n, dE/dλ = v·n.
        // Interchange strain and λ derivatives, holding v = dE_U/dn fixed.
        // Two field solves give all six components including charge relaxation.
        const double step = hubbard_field(f, out.dq);
        const std::vector<double> converged = mix_in;
        auto probe = [&] {
            std::array<double, 6> shifted{};
            evaluate(converged.data(), &dV, [](Scf&, const SccOutcome&) {}, {nullptr, shifted.data()});
            return shifted;
        };
        const auto plus = probe();
        for (double& v : dV)
            v = -v;
        const auto minus = probe();
        for (std::size_t i = 0; i < strain.size(); ++i)
            strain[i] += (plus[i] - minus[i]) / (2. * step);
    }
    if (with_stress)
        out.stress = stress_of(strain, f.box);
    return energy;
}

std::array<double, 6> DFTB2::Workspace::stress_of(const std::array<double, 6>& strain, const Box& box)
{
    const double volume = box.volume();
    if (!(volume > 0.))
        throw std::runtime_error("DFTB2: non-positive box volume for stress");
    std::array<double, 6> stress;
    for (std::size_t i = 0; i < stress.size(); ++i)
        stress[i] = -strain[i] / volume;
    return stress;
}

} // namespace ATV::cpu::semiempirical
