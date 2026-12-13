/// @file tests/cpu/planewave/internal/test_pw_forces.cpp
/// @brief Unit tests of `pw_forces_from_bands`
///        (cpu/planewave/internal/pw_forces.h) on prepared synthetic NC
///        operators (tests/cpu/planewave/nc_gauge_fixture.h), without SCF.
#include "atomiverse/cpu/planewave/internal/pw_forces.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"

#include "cpu/planewave/nc_gauge_fixture.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(PwForces, PwForcesFromBandsMatchesSignedFullDPositionDerivative) {
    using namespace nc_gauge_test;
    const auto grid = modes(true);
    const auto coefficients = wave(grid);
    const auto radial = potential(1, true, 3);
    PWSetup setup;
    PWWorkspace workspace;
    prepare(setup, workspace, radial, grid, coefficients);
    cpu::Frame frame(2);
    const auto bohr = units::convert(1., units::Length::Bohr, units::Length::Angstrom);
    Mat3 cell;
    for (int axis = 0; axis < 3; ++axis)
        cell(axis, axis) = 5 * bohr;
    frame.box.set_cell(cell);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_x)[atom] = setup.ions.positions[atom][0] * bohr;
        frame.span(kAtom_y)[atom] = setup.ions.positions[atom][1] * bohr;
        frame.span(kAtom_z)[atom] = setup.ions.positions[atom][2] * bohr;
    }
    FinalBandState state;
    state.orbital_density_G.resize(grid.count());
    auto& block = state.local_blocks.emplace_back();
    block.k_weight = .37;
    block.coefficients = workspace.wfc;
    block.occupations = {.5, -.8, .25};
    const auto total = pw_forces_from_bands(frame, setup.ions, grid, setup.mesh.gv_k,
                                            setup.mesh.kb_proj_k, state);
    const auto ionic = pw_forces_from_bands(frame, setup.ions, grid, setup.mesh.gv_k, {}, state);
    const auto energy = [&] {
        const auto action = full_d_h(radial, setup, coefficients);
        double value = 0;
        for (std::size_t index = 0; index < action.size(); ++index)
            value += block.k_weight * block.occupations[index / grid.count()]
                     * std::real(std::conj(coefficients[index]) * action[index]);
        return value;
    };
    const auto conversion = units::convert(1., units::Force::eVPerAngstrom,
                                           units::Force::HartreePerBohr);
    constexpr double step = 1e-5;
    for (int atom = 0; atom < 2; ++atom)
        for (int axis = 0; axis < 3; ++axis) {
            auto& position = setup.ions.positions[atom][axis];
            const auto reference = position;
            position = reference + step;
            const auto plus = energy();
            position = reference - step;
            const auto minus = energy();
            position = reference;
            EXPECT_NEAR((total[atom][axis] - ionic[atom][axis]) * conversion,
                        (minus - plus) / (2 * step), 1e-8);
        }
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
    prepare(p, p_ws, potential(1, true, 3), g, c);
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
