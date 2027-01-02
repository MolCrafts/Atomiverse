#include "result_units.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"

namespace ATV::cpu::semiempirical::internal
{
void Dftb3Density::prepare_force_densities()
{
    if (!force)
        throw std::logic_error("DFTB3: prepare derivative storage before requesting forces or stress");
    for (auto& axis : forces)
        std::ranges::fill(axis, 0.);
    if (mesh)
    {
        mesh->weight_density();
    }
    else
    {
        // At fixed electron count the occupation response cancels against T dS.
        if (!filling)
            throw std::logic_error("DFTB3: prepare orbital filling before computing force densities");
        filling->density(h, force->W, true);
        if (spin)
        {
            // Band energy has consumed H0. Reuse it for the beta Pulay matrix.
            spin->filling.density(spin->h, h0, true);
            spin_force_densities_3ob(force->W, h0, spin->magnetic, p, spin->p);
        }
    }
}

void Dftb3Density::publish(Frame& f, const std::vector<double>& q, bool want_forces, bool accumulate,
                           const DftbImages* images, std::array<double, 6>* stress, const PairList* molecule)
{
    if (stress && (!images || !lattice))
        throw std::logic_error("DFTB3: stress requires a full periodic NeighborList");
    if (want_forces || stress != nullptr)
    {
        prepare_force_densities();
        const double volume = f.box.volume() * to_angstrom * to_angstrom * to_angstrom;
        if (!lattice && !spin)
            molecule = &kernel.cluster_pairs();
        analytic_forces_3ob(*force, n, el, offset, species, x, y, bz, q, forces[0].data(), forces[1].data(),
                            forces[2].data(), want_forces, stress ? stress->data() : nullptr, volume, &kernel, v, p,
                            lattice.get(), mesh ? &*mesh : nullptr, images, molecule);
        if (stress)
        {
            std::array<double, 6> strain{};
            lattice->add_strain(q, species, u, du, *images, strain.data());
            auto& virial = f.meta.get(kStress);
            const double pressure = pressure_per_ev_a3(f);
            for (std::size_t i = 0; i < stress->size(); ++i)
            {
                // D3 returns the negative strain derivative in Hartree. Both
                // terms count the two entries varied by a symmetric shear.
                double& value = (*stress)[i];
                const double d3 = correction ? correction->virial[i] : 0.;
                value += (d3 - strain[i]) * units::kHartreeInEv / volume;
                if (i >= 3)
                    value *= 0.5;
                virial[i] = (accumulate ? virial[i] : 0.) + frame_energy(value * volume);
                value *= pressure;
            }
        }
    }
    if (want_forces)
    {
        int axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            auto col = f.span(key);
            for (int a = 0; a < n; ++a)
            {
                const double d3 =
                    correction ? correction->forces[a][axis] * units::kHartreeInEv * units::kAngstromInBohr : 0.;
                col[a] = (accumulate ? col[a] : 0.) + (forces[axis][a] + d3) * from_force;
            }
            ++axis;
        }
    }
    auto charge = f.span(kAtom_charge);
    for (int a = 0; a < n; ++a)
        charge[a] = -q[a] * from_charge;
}
} // namespace ATV::cpu::semiempirical::internal
