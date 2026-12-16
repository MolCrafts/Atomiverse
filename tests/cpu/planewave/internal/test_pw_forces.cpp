/// @file tests/cpu/planewave/internal/test_pw_forces.cpp
/// @brief Unit tests of `pw_forces_from_bands`
///        (cpu/planewave/internal/pw_forces.h) on prepared synthetic NC
///        operators (tests/cpu/planewave/nc_gauge_fixture.h), without SCF.
#include "atomiverse/cpu/planewave/internal/pw_forces.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"

#include "cpu/planewave/nc_gauge_fixture.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(PwForces, PwForcesFromBandsContractsFullDAtNonzeroK) {
    using namespace nc_gauge_test;
    const auto grid = modes(true);
    const auto coefficients = wave(grid);
    const auto data = potential(1, true, 3); // s, p, d and f channels
    PWSetup setup;
    PWWorkspace workspace;
    prepare(setup, workspace, data, grid, coefficients);
    setup.ions.positions.resize(1);
    setup.ions.atom_species.resize(1);
    setup.ions.ionic_charges.resize(1);
    setup.mesh.kb_proj_k[0].resize(1);
    cpu::Frame frame(1);
    const double bohr =
        units::convert(1., units::Length::Bohr, units::Length::Angstrom);
    Mat3 cell;
    for (int axis = 0; axis < 3; ++axis)
        cell(axis, axis) = 5 * bohr;
    frame.box.set_cell(cell);
    frame.span(kAtom_x)[0] = setup.ions.positions[0][0] * bohr;
    frame.span(kAtom_y)[0] = setup.ions.positions[0][1] * bohr;
    frame.span(kAtom_z)[0] = setup.ions.positions[0][2] * bohr;
    frame.span(kAtom_atomic_number)[0] = 1;
    FinalBandState state;
    state.orbital_density_G.resize(grid.g.size());
    auto& block = state.local_blocks.emplace_back();
    block.k_weight = .37;
    block.coefficients = workspace.wfc;
    block.occupations = {1.8, .42, -.03};
    // Zero orbital density and no Ewald term: the total is the KB force.
    const double to_ha_bohr = units::convert(1., units::Force::eVPerAngstrom,
                                             units::Force::HartreePerBohr);
    const auto projected = pw_forces_from_bands(
        frame, setup.ions, grid, setup.mesh.gv_k, setup.mesh.kb_proj_k, state);
    std::vector<Vec3> moments(1, Vec3::zeros());
    nonlocal_frozen_virial(data, grid, setup.ions.positions,
                           {coefficients, block.occupations, block.k_weight},
                           setup.ions.vol_bohr, moments);
    EXPECT_THROW(pw_forces_from_bands(frame, setup.ions, grid, setup.mesh.gv_k,
                                      setup.mesh.kb_proj_k, state, nullptr,
                                      moments),
                 std::invalid_argument);
    const auto fused =
        pw_forces_from_bands(frame, setup.ions, grid, setup.mesh.gv_k, {},
                             state, nullptr, std::move(moments));
    const auto applied = full_d_h(data, setup, coefficients);
    for (int axis = 0; axis < 3; ++axis) {
        double expected = 0;
        for (std::size_t lane = 0; lane < applied.size(); ++lane) {
            const auto band = lane / grid.g.size();
            const auto mode = lane % grid.g.size();
            expected +=
                2 * block.k_weight * block.occupations[band]
                * (grid.g[mode][axis] + grid.kvec[axis])
                * std::imag(std::conj(applied[lane]) * coefficients[lane]);
        }
        EXPECT_NEAR(projected.at(0)[axis] * to_ha_bohr, expected, 1e-12);
        EXPECT_NEAR(fused.at(0)[axis] * to_ha_bohr, expected, 1e-12);
    }
    setup.mesh.kb_proj_k[0][0][0].beta_G.resize({1, 1});
    EXPECT_THROW(pw_forces_from_bands(frame, setup.ions, grid, setup.mesh.gv_k,
                                      setup.mesh.kb_proj_k, state),
                 std::invalid_argument);
}

TEST(PwForces, PwForcesFromBandsAddsCoreForceWithAtomicPhase) {
    // One ion at x = π/2 Bohr, V_xc = 1 on G = ±x̂ and a zero valence density:
    // F_x = Ω Σ_G G Re[i V*(G) e^{−iG·R}] f(|G|) = 2Ω f(1) with the core form
    // factor f(q) = 4π j₀(q)/Ω of a three-point mesh (r²ρ_c = (0, .75, 0)).
    using namespace nc_gauge_test;
    const auto basis = modes(false);
    PWSetup setup;
    PWWorkspace workspace;
    prepare(setup, workspace, potential(1, true), basis, wave(basis));
    auto& ions = setup.ions;
    ions.positions = {{M_PI / 2, 0, 0}};
    ions.atom_species = {0};
    ions.ionic_charges = {1};
    auto radial = std::make_shared<NcPotentialData>();
    radial->r = {0, 1, 2};
    radial->rab = {1, 1, 1};
    radial->rho_core = {0, .75, 0};
    GVectorList grid;
    grid.g = {{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    const std::vector<std::shared_ptr<const NcPotentialData>> core_species{
        radial};
    ions.core.prepare(grid, core_species, ions.vol_bohr);
    cpu::Frame frame(1);
    const double bohr =
        units::convert(1., units::Length::Bohr, units::Length::Angstrom);
    frame.box = cpu::Box::cubic(5 * bohr); // Ω = 125 Bohr³ as in `ions`
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] =
        units::convert(M_PI / 2, units::Length::Bohr, units::Length::Angstrom);
    frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    FinalBandState state;
    state.orbital_density_G.resize(3);
    EXPECT_THROW(pw_forces_from_bands(frame, ions, grid, {}, {}, state),
                 std::invalid_argument);
    state.core_potential_G = {0, 1, 1};
    const auto forces = pw_forces_from_bands(frame, ions, grid, {}, {}, state);
    EXPECT_NEAR(forces[0][0] / units::kHartreePerBohrInEvPerAngstrom,
                8 * M_PI * std::sin(1.), 1e-8);
    EXPECT_NEAR(forces[0][1], 0, 1e-12);
    EXPECT_NEAR(forces[0][2], 0, 1e-12);
}

// No SCF or XC point law: force is linear in the supplied occupation when its
// orbital density scales with that occupation. One ion avoids a large ionic
// background obscuring the tiny electronic force. Signed controls test only
// these prepared operators, not a signed-density SCF model.
TEST(PwForces, PwForcesFromBandsKeepsTinySignedOccupationsLinear) {
    using namespace nc_gauge_test;
    const auto g = modes(false);
    const auto c = wave(g);
    PWSetup p;
    PWWorkspace p_ws;
    prepare(p, p_ws, potential(1, true), g, c);
    auto& ws = p_ws;
    p.ions.positions.resize(1);
    ws.atom_pos_bohr = p.ions.positions;
    p.ions.atom_species.resize(1);
    p.ions.ionic_charges.resize(1);
    p.mesh.kb_proj_k[0].resize(1);
    ws.kb_proj = p.mesh.kb_proj_k[0];
    ws.nc = (g.nx / 2 + 1) * g.ny * g.nz;
    ws.eigenvalues = xt::zeros<AccReal>({std::size_t(3)});

    cpu::Frame frame(1);
    const double bohr =
        units::convert(1., units::Length::Bohr, units::Length::Angstrom);
    Mat3 cell;
    for (int axis = 0; axis < 3; ++axis)
        cell(axis, axis) = 5 * bohr;
    frame.box.set_cell(cell);
    frame.span(kAtom_x)[0] = ws.atom_pos_bohr[0][0] * bohr;
    frame.span(kAtom_y)[0] = ws.atom_pos_bohr[0][1] * bohr;
    frame.span(kAtom_z)[0] = ws.atom_pos_bohr[0][2] * bohr;
    frame.span(kAtom_atomic_number)[0] = 1;

    DensityBuilder density;
    density.prepare(ws);
    const auto evaluate = [&](double occupation) {
        FinalBandState state;
        FinalBandBlock block;
        block.ik = 0;
        block.k_weight = .37;
        block.coefficients = ws.wfc;
        block.occupations = {occupation, 0, 0};
        state.local_blocks.push_back(block);
        density.begin(ws);
        density.accumulate_kpoint(ws, block.k_weight, 3,
                                  block.occupations.data());
        xt::xarray<C> rho;
        density.extract(ws, rho);
        state.orbital_density_G.assign(rho.begin(), rho.end());
        return pw_forces_from_bands(frame, p.ions, p.gv0, p.mesh.gv_k,
                                    p.mesh.kb_proj_k, state);
    };
    const auto zero = evaluate(0), full = evaluate(1);
    double scale = 0;
    for (int axis = 0; axis < 3; ++axis)
        scale = std::max(scale, std::abs(full[0][axis] - zero[0][axis]));
    ASSERT_GT(scale, 1e-3);
    for (double occupation : {5e-15, -5e-15, 1e-16}) {
        SCOPED_TRACE(::testing::Message() << "occupation=" << occupation);
        const auto tail = evaluate(occupation);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR((tail[0][axis] - zero[0][axis]) / occupation,
                        full[0][axis] - zero[0][axis], 1e-8 + 1e-7 * scale);
    }
}
