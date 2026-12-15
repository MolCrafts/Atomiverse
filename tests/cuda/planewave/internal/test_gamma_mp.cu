#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cuda/planewave/internal/gamma_mp.cuh"
#include "atomiverse/electronic/smearing.h"
#include <gtest/gtest.h>

namespace {
void check_signed_filling(int bands, double width, int alpha, bool reverse_modes = false, int shift = 0) {
    using namespace ATV;
    namespace host = cpu::pw::internal;
    namespace device = ATV::cuda::pw::internal;
    cpu::Frame frame(3);
    Mat3 cell{};
    cell(0, 0) = 4.2 * .998;
    cell(0, 1) = .3 * .998;
    cell(0, 2) = .2 * .998;
    cell(1, 1) = 4.;
    cell(1, 2) = .1;
    cell(2, 2) = 3.8;
    frame.box.set_cell(cell);
    const double positions[][3] = {{1.2, 1.1, 1.}, {2.1, 1.6, 1.3}, {1.6, 2.25, 1.8}};
    for (int atom = 0; atom < 3; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = positions[atom][0] * .998;
        frame.span(kAtom_y)[atom] = positions[atom][1];
        frame.span(kAtom_z)[atom] = positions[atom][2];
    }
    const std::shared_ptr<const electronic::NormConservingPotential> hydrogen =
        std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1");
    host::PWSetup problem;
    host::PWWorkspace workspace;
    host::setup_pw_problem(frame, std::span{&hydrogen, 1}, 6., 1, problem, workspace);
    constexpr auto xc = cpu::xc::XCType::LSDA;
    device::DeviceDensity density(problem.grid(), workspace.density().total, .35, 5,
                                  xc, true, alpha, 3 - alpha, 3);
    // Reverse only the device input so the representative of every ±G
    // changes and the zero mode need not be the first column.
    auto& input = problem.mesh.gv_k[0];
    const auto reverse = [&] {
        std::reverse(input.g.begin(), input.g.end());
        std::reverse(input.ekin.begin(), input.ekin.end());
        for (auto* labels : {&input.h, &input.k, &input.l})
            std::reverse(labels->begin(), labels->end());
    };
    // A cyclic shift splits pairs across the wrap and changes only some
    // representatives, exercising both orientations in the same block grid.
    const auto rotate = [&](int offset) {
        const auto move = [offset](auto& entries) {
            std::rotate(entries.begin(), entries.begin() + offset, entries.end());
        };
        move(input.g);
        move(input.ekin);
        for (auto* labels : {&input.h, &input.k, &input.l}) move(*labels);
    };
    if (reverse_modes) reverse();
    if (shift) rotate(shift);
    device::GammaMp solver(density, problem, bands, width, 1, 1e-9);
    if (shift) rotate(input.count() - shift);
    if (reverse_modes) reverse();
    cpu::pw::PWResult result;
    double residual = 0.;
    const auto state = solver.retrieve(result, residual);
    EXPECT_EQ(state.stream, density.stream());
    const int size = problem.mesh.gv_k[0].count();
    std::vector<std::complex<double>> coefficients(2 * bands * size), action(size);
    std::vector<double> weights(2 * bands), spectrum;
    ASSERT_EQ(cudaMemcpy(coefficients.data(), state.coefficients,
                         coefficients.size() * sizeof(coefficients[0]), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(weights.data(), state.weights, weights.size() * sizeof(double),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    if (shift)
        for (int col = 0; col < 2 * bands; ++col) {
            auto end = coefficients.begin() + (col + 1) * size;
            std::rotate(end - size, end - shift, end);
        }
    if (reverse_modes)
        for (int col = 0; col < 2 * bands; ++col)
            std::reverse(coefficients.begin() + col * size,
                         coefficients.begin() + (col + 1) * size);
    workspace.nspin = 2;
    workspace.rho_spin_G.resize(2);
    workspace.V_xc_spin_G.resize(2);
    for (int spin = 0; spin < 2; ++spin) {
        workspace.rho_spin_G[spin] = workspace.rho_G * ((spin ? 3 - alpha : alpha) / 3.);
        workspace.V_xc_spin_G[spin].resize({workspace.rho_G.size()});
    }
    host::PoissonSolver{}.step(workspace);
    host::XCBuilder builder;
    builder.prepare(workspace);
    builder.step_spin(workspace, xc);
    host::VeffBuilder potential;
    potential.prepare(workspace);
    host::DavidsonSolver davidson(bands, 1e-10, 40);
    davidson.prepare(workspace);
    const auto original = workspace.point();
    std::vector<std::complex<double>> cpu_coefficients(coefficients.size());
    for (int spin = 0; spin < 2; ++spin) {
        workspace.bind(original);
        workspace.V_xc_G = workspace.V_xc_spin_G[spin];
        potential.step(workspace);
        workspace.bind(problem.mesh.point(0));
        davidson.step(workspace);
        for (int band = 0; band < bands; ++band) {
            const auto* column = coefficients.data() + (spin * bands + band) * size;
            host::pw_apply_h(workspace, column, action.data());
            const double eigenvalue = workspace.eigenvalues[band];
            spectrum.push_back(eigenvalue);
            double squared = 0.;
            for (int row = 0; row < size; ++row) {
                cpu_coefficients[(spin * bands + band) * size + row] = workspace.wfc(band, row);
                squared += std::norm(action[row] - eigenvalue * column[row]);
            }
            EXPECT_LE(std::sqrt(squared), 1e-10);
        }
    }
    constexpr auto mp = electronic::Smearing::methfessel_paxton;
    const std::vector<double> unit(2 * bands, 1.);
    const auto mu = electronic::find_fermi_level(spectrum, unit, 3., width, mp, 1, 1);
    const auto expected = electronic::fill_occupations(spectrum, unit, mu, width, mp, 1, 1);
    EXPECT_NEAR(result.e_fermi, 2 * mu, 1e-10);
    EXPECT_NEAR(result.e_entropy, -2 * width * expected.entropy, 1e-10);
    EXPECT_LT(*std::min_element(weights.begin(), weights.end()), 0.);
    for (int index = 0; index < 2 * bands; ++index)
        EXPECT_NEAR(weights[index], expected.occ[index], 1e-9);

    const auto& wave = problem.mesh.gv_k[0];
    const auto& sphere = problem.gv0;
    std::vector<std::complex<double>> density_modes(sphere.count());
    std::vector<std::complex<double>> mixed(2 * sphere.count());
    for (int spin = 0; spin < 2; ++spin) {
        ASSERT_EQ(cudaMemcpy(density_modes.data(), state.density[spin],
                             density_modes.size() * sizeof(density_modes[0]),
                             cudaMemcpyDeviceToHost), cudaSuccess);
        for (int mode = 0; mode < sphere.count(); ++mode) {
            std::complex<double> sum{};
            std::complex<double> cpu_sum{};
            for (int left = 0; left < size; ++left) {
                for (int right = 0; right < size; ++right) {
                    if ((wave.h[left] - wave.h[right] - sphere.h[mode]) % sphere.nx
                        || (wave.k[left] - wave.k[right] - sphere.k[mode]) % sphere.ny
                        || (wave.l[left] - wave.l[right] - sphere.l[mode]) % sphere.nz)
                        continue;
                    for (int band = 0; band < bands; ++band) {
                        const int index = spin * bands + band;
                        const auto* column = coefficients.data() + index * size;
                        sum += weights[index] * column[left] * std::conj(column[right]);
                        const auto* cpu_column = cpu_coefficients.data() + index * size;
                        cpu_sum += expected.occ[index] * cpu_column[left] * std::conj(cpu_column[right]);
                    }
                }
            }
            const auto initial = workspace.rho_spin_G[spin][mode];
            mixed[spin * sphere.count() + mode] =
                initial + .35 * (cpu_sum / problem.ions.vol_bohr - initial);
            EXPECT_LT(std::abs(density_modes[mode] - sum / problem.ions.vol_bohr), 1e-12)
                << spin << " mode " << mode;
            EXPECT_LT(std::abs(density_modes[mode] - cpu_sum / problem.ions.vol_bohr), 1e-10)
                << spin << " CPU mode " << mode;
        }
    }

    // One bounded step tests the WHILE exit and the first joint commit.
    // The unconditional refresh must leave the accepted channels untouched.
    solver.launch();
    solver.retrieve(result, residual);
    EXPECT_EQ(result.iterations, 1);
    EXPECT_FALSE(result.converged);
    const auto accepted = density.spin_density_device_view();
    for (int spin = 0; spin < 2; ++spin) {
        ASSERT_EQ(cudaMemcpy(density_modes.data(), accepted.rho[spin],
                             density_modes.size() * sizeof(density_modes[0]),
                             cudaMemcpyDeviceToHost), cudaSuccess);
        for (int mode = 0; mode < sphere.count(); ++mode)
            EXPECT_LT(std::abs(density_modes[mode] - mixed[spin * sphere.count() + mode]),
                      1e-10) << spin << " mixed CPU mode " << mode;
    }
}
} // namespace

TEST(GammaMp, RetrieveMatchesCpuHamiltonianAndSharedSignedFilling) {
    // Partial warp on the regression deck, then all 32 lanes with a broad
    // distribution so even the upper retained levels enter the count.
    check_signed_filling(5, .02, 2);
    check_signed_filling(5, .02, 1);
    check_signed_filling(5, .02, 2, true);
    check_signed_filling(5, .02, 1, false, 17);
    check_signed_filling(16, .25, 2);
}
