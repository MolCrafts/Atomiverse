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
double DFTB2::Workspace::add_dispersion(Frame& f, const DftbD3& d3, bool want_forces, bool want_stress)
{
    // Also below a lattice Hamiltonian: without its own lattice sum D3 needs the molecule whole.
    std::optional<cpu::internal::OpenPositions> open;
    if (!d3.periodic)
        open.emplace(f);
    const int n_at = f.nlocal();
    const int* type = f.span(kAtom_atomic_number).data();
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);

    std::vector<int> Z(static_cast<std::size_t>(n_at));
    std::vector<std::array<double, 3>> pos(static_cast<std::size_t>(n_at));
    for (int a = 0; a < n_at; ++a)
    {
        const int zi = type[a];
        if (zi != 1 && zi != 6 && zi != 7 && zi != 8)
        {
            throw std::runtime_error("DFTB2 D3: element Z=" + std::to_string(zi) +
                                     " is not in the in-tree D3 table (no fallback)");
        }
        Z[static_cast<std::size_t>(a)] = zi;
        pos[static_cast<std::size_t>(a)] = {static_cast<double>(x[a]) * units::kAngstromInBohr,
                                            static_cast<double>(y[a]) * units::kAngstromInBohr,
                                            static_cast<double>(z[a]) * units::kAngstromInBohr};
    }

    double cell[3] = {0.0, 0.0, 0.0};
    bool periodic = false;
    if (d3.periodic)
    {
        if (!f.box.is_orthorhombic())
            throw std::runtime_error("DFTB2 D3: the periodic sum requires an orthorhombic box");
        cell[0] = f.box.length(0) * units::kAngstromInBohr;
        cell[1] = f.box.length(1) * units::kAngstromInBohr;
        cell[2] = f.box.length(2) * units::kAngstromInBohr;
        periodic = true;
    }
    if (!dispersion_params)
        prepare_dispersion(f);
    const gpw::D3Result res = gpw::dftd3_pbe_bj(Z, pos, cell, periodic, *dispersion_params,
                                                d3.cutoff * units::kAngstromInBohr, d3.s6, d3.s8, d3.a1, d3.a2,
                                                /*tanh_cn=*/false, d3.three_body, &atm,
                                                /*energy_only=*/!want_forces && !want_stress);

    // Ha/Bohr -> eV/Angstrom
    const double f_conv = units::kHartreeInEv * units::kAngstromInBohr;
    std::vector<std::array<double, 3>> f_d3_ev(static_cast<std::size_t>(n_at), {0.0, 0.0, 0.0});
    for (int a = 0; a < n_at; ++a)
    {
        const auto& fa = res.forces[static_cast<std::size_t>(a)];
        f_d3_ev[static_cast<std::size_t>(a)] = {fa[0] * f_conv, fa[1] * f_conv, fa[2] * f_conv};
    }

    if (want_forces)
    {
        AccReal* fx = force[0].data();
        AccReal* fy = force[1].data();
        AccReal* fz = force[2].data();
        for (int a = 0; a < n_at; ++a)
        {
            const auto& fa = f_d3_ev[static_cast<std::size_t>(a)];
            fx[a] += static_cast<AccReal>(fa[0]);
            fy[a] += static_cast<AccReal>(fa[1]);
            fz[a] += static_cast<AccReal>(fa[2]);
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
