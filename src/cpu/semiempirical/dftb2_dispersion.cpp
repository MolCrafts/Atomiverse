/// @file src/cpu/semiempirical/dftb2_dispersion.cpp
/// @brief Additive D3(BJ) dispersion of DFTB2.
#include "dftb2_workspace.h"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"

namespace ATV::cpu::semiempirical
{

/// Grimme D3(BJ), which depends on the geometry alone. Adds its forces and
/// stress to the results.
/// @return Energy [eV].
double DFTB2::Workspace::add_dispersion(Frame& f, const DftbD3& d3, bool want_forces, bool want_stress,
                                        const LaunchContext* image_ctx)
{
    // Also below a lattice Hamiltonian: without its own lattice sum D3 needs the molecule whole.
    std::optional<cpu::internal::OpenPositions> open;
    if (!d3.periodic)
        open.emplace(f);
    const int n_at = f.nlocal();
    const int* type = f.span(kAtom_atomic_number).data();
    for (int i = 0; i < n_at; ++i)
    {
        if (type[i] != 1 && type[i] != 6 && type[i] != 7 && type[i] != 8)
            throw std::runtime_error("DFTB2 D3: unsupported element Z=" + std::to_string(type[i]));
    }
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);

    if (!dispersion_params)
        prepare_dispersion(f);
    const double cutoff = d3.cutoff * units::kAngstromInBohr;
    const bool gradients = want_forces || want_stress;
    gpw::D3Result cluster;
    const gpw::D3Result* output = nullptr;
    if (d3.periodic)
    {
        output = &periodic_d3.evaluate(*image_ctx, {type, static_cast<std::size_t>(n_at)}, *dispersion_params, cutoff,
                                       d3.s6, d3.s8, d3.a1, d3.a2, d3.three_body ? &atm : nullptr, gradients);
    }
    else
    {
        const std::vector<int> elements(type, type + n_at);
        std::vector<std::array<double, 3>> pos(n_at);
        for (int i = 0; i < n_at; ++i)
            pos[i] = {x[i] * units::kAngstromInBohr, y[i] * units::kAngstromInBohr, z[i] * units::kAngstromInBohr};
        const double cell[3]{};
        cluster = gpw::dftd3_pbe_bj(elements, pos, cell, false, *dispersion_params, cutoff, d3.s6, d3.s8, d3.a1, d3.a2,
                                    false, d3.three_body, &atm, !gradients);
        output = &cluster;
    }
    const auto& res = *output;
    if (want_forces)
    {
        const double scale = units::kHartreeInEv * units::kAngstromInBohr;
        for (int i = 0; i < n_at; ++i)
        {
            for (int a = 0; a < 3; ++a)
                force[a][i] += static_cast<AccReal>(res.forces[i][a] * scale);
        }
    }

    if (want_stress)
    {
        auto& stress = owner->last_stress_;
        const double vol = f.box.volume();
        if (!(vol > 0.0))
            throw std::runtime_error("DFTB2 D3: non-positive box volume for stress");
        // Analytic pair virial from D3 (image-aware when periodic). W [Ha]
        // from Bohr·(Ha/Bohr); σ [eV/Å³] = W·(Ha→eV) / V_Å³.
        const double w2e = units::kHartreeInEv / vol;
        for (std::size_t v = 0; v < stress.size(); ++v)
            stress[v] += res.virial[v] * w2e;
    }
    return res.energy * units::kHartreeInEv;
}

} // namespace ATV::cpu::semiempirical
