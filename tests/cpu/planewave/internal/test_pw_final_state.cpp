/// @file tests/cpu/planewave/internal/test_pw_final_state.cpp
/// @brief Unit test of `extract_final_bands` (cpu/planewave/internal/
///        pw_final_state.h). Frozen-input final-band component: no SCF,
///        public Driver or stress calls.
#include "atomiverse/cpu/planewave/internal/pw_final_state.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <string>

using namespace ATV;
using namespace ATV::cpu::pw::internal;
namespace
{
using Complex = std::complex<AccReal>;
struct Case
{
    int mesh;
    int style; // 0 restricted, 1 populated spin, 2 empty beta seed
    electronic::Smearing smearing;
    std::string name;
    bool padded = false;
};
cpu::Frame silicon()
{
    cpu::Frame frame(2);
    Mat3 h;
    constexpr double columns[3][3] = {{.10, 2.70, 2.65}, {2.75, .05, 2.70}, {2.65, 2.75, .15}};
    for (int c = 0; c < 3; ++c)
    {
        for (int r = 0; r < 3; ++r)
            h(r, c) = columns[c][r];
    }
    frame.box.set_cell(h);
    constexpr double positions[2][3] = {{.2, .3, .4}, {1.57, 1.66, 1.75}};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 14;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 28.0855;
        frame.span(kAtom_x)[i] = positions[i][0];
        frame.span(kAtom_y)[i] = positions[i][1];
        frame.span(kAtom_z)[i] = positions[i][2];
    }
    return frame;
}
void expect_same_result(const cpu::pw::PWResult& a, const cpu::pw::PWResult& b)
{
    EXPECT_DOUBLE_EQ(a.energy, b.energy);
    EXPECT_DOUBLE_EQ(a.energy_ha, b.energy_ha);
    EXPECT_EQ(a.converged, b.converged);
    EXPECT_EQ(a.iterations, b.iterations);
    EXPECT_DOUBLE_EQ(a.magnetization, b.magnetization);
    EXPECT_DOUBLE_EQ(a.e_fermi, b.e_fermi);
    EXPECT_DOUBLE_EQ(a.n_elec_occ, b.n_elec_occ);
    EXPECT_DOUBLE_EQ(a.e_entropy, b.e_entropy);
    EXPECT_EQ(a.n_kpts, b.n_kpts);
    EXPECT_EQ(a.n_kpts_local, b.n_kpts_local);
}
template <class Array>
void expect_same_array(const Array& a, const Array& b)
{
    ASSERT_EQ(a.shape(), b.shape());
    EXPECT_TRUE(std::equal(a.begin(), a.end(), b.begin()));
}
class PwFinalState : public ::testing::TestWithParam<Case>
{
};
TEST(MinorityWeights, ObserveDistinguishesTinyTailsAndSignedCancellation)
{
    MinorityWeights weights;
    weights.observe(0);
    EXPECT_TRUE(weights.empty());
    weights.observe(1e-40);
    EXPECT_FALSE(weights.empty());
    EXPECT_FALSE(weights.negative);
    weights.observe(-1e-40);
    EXPECT_TRUE(weights.positive && weights.negative);
    EXPECT_FALSE(weights.empty());
}
namespace
{
void expect_published_spectrum(const FinalBandState& state, const FinalBandBlock& block, int nk)
{
    const auto n = block.occupations.size();
    ASSERT_EQ(state.occupations.size(), 2 * static_cast<std::size_t>(nk) * n);
    ASSERT_EQ(state.eigenvalues_ha.size(), state.occupations.size());
    const auto offset = (block.spin * nk + block.ik) * n;
    for (std::size_t b = 0; b < n; ++b)
    {
        EXPECT_EQ(state.occupations[offset + b], block.occupations[b]);
        EXPECT_EQ(state.eigenvalues_ha[offset + b], block.epsilon_ha[b]);
    }
}

void expect_orthonormal(const FinalBandBlock& block)
{
    double orthogonality_error = 0;
    for (std::size_t a = 0; a < block.occupations.size(); ++a)
    {
        for (std::size_t b = 0; b < block.occupations.size(); ++b)
        {
            Complex overlap{};
            for (std::size_t g = 0; g < block.coefficients.shape(1); ++g)
                overlap += std::conj(block.coefficients(a, g)) * block.coefficients(b, g);
            orthogonality_error = std::max(orthogonality_error, std::abs(overlap - (a == b ? 1. : 0.)));
        }
    }
    EXPECT_LT(orthogonality_error, 1e-10);
}

/// @return Sum of the occupations.
double expect_fermi_dirac(const FinalBandBlock& block, double mu, double width)
{
    double charge = 0;
    for (std::size_t band = 0; band < block.occupations.size(); ++band)
    {
        const double offset = (block.epsilon_ha[band] - mu) / width;
        EXPECT_DOUBLE_EQ(block.occupations[band], 1 / (1 + std::exp(offset)));
        charge += block.occupations[band];
    }
    return charge;
}

void expect_spin_density(const Case& c, const FinalBandState& state, const std::array<double, 2>& electrons,
                         double volume)
{
    if (!c.style)
    {
        EXPECT_TRUE(state.orbital_spin_density_G.empty());
        EXPECT_DOUBLE_EQ(state.auxiliary_magnetization, 0);
        return;
    }
    ASSERT_EQ(state.orbital_spin_density_G.size(), 2);
    for (int spin = 0; spin < 2; ++spin)
        EXPECT_NEAR(state.orbital_spin_density_G[spin][0].real() * volume, electrons[spin], 1e-9);
    const double magnetization =
        (state.orbital_spin_density_G[0][0] - state.orbital_spin_density_G[1][0]).real() * volume;
    EXPECT_NEAR(magnetization, electrons[0] - electrons[1], 1e-7);
    EXPECT_NEAR(magnetization, state.auxiliary_magnetization, 1e-7);
    if (c.smearing != electronic::Smearing::none)
    {
        EXPECT_GT(std::abs(magnetization), 1e-4) << "Shared mu must allow M to change from the fixed-filling seed";
    }
    else if (c.style == 2)
    {
        for (auto value : state.orbital_spin_density_G[1])
            EXPECT_EQ(value, Complex{});
    }
}

void expect_entropy(const Case& c, const FinalBandState& state, double smallest_occupation)
{
    if (c.smearing == electronic::Smearing::none)
    {
        EXPECT_DOUBLE_EQ(state.auxiliary_mu_ha, 0);
        EXPECT_DOUBLE_EQ(state.auxiliary_entropy, 0);
        return;
    }
    const bool signed_filling = c.smearing == electronic::Smearing::methfessel_paxton;
    if (signed_filling)
    {
        EXPECT_LT(smallest_occupation, -1e-8);
    } // Detect forbidden positive-only filling.
    if (signed_filling && c.style != 2)
    {
        EXPECT_LT(state.auxiliary_entropy, 0); // Signed generalized entropy.
    }
    else
    {
        EXPECT_GT(state.auxiliary_entropy, 0);
    }
}
} // namespace

TEST_P(PwFinalState, ExtractFinalBandsPreservesReferenceAndFillsOneFrozenSweep)
{
    const auto& c = GetParam();
    const auto frame = silicon();
    auto potential = std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4");
    cpu::pw::PW method{{potential}, 12, cpu::xc::XCType::LSDA};
    method.set_k_points({{c.mesh, c.mesh, c.mesh}, true, false});
    method.set_convergence(1e-10);
    method.set_spin(c.style != 0, c.style == 2 ? 9 : 1);
    method.set_smearing(c.smearing, .08); // Ry; finite-temperature component fixture only.
    method.set_extra_bands(2);
    PWSetup problem;
    PWWorkspace ws;
    const std::array<int, 3> padded{32, 36, 40};
    setup_pw_problem(frame, method.potentials(), 12, method.k_points(), problem, ws,
                     c.padded ? padded : std::array<int, 3>{});
    if (c.padded)
    {
        ASSERT_NE(compact_band_grid(problem.gv0, problem.mesh.gv_k, padded), padded);
    }
    ASSERT_EQ(problem.ions.n_elec, 8);
    ASSERT_EQ(problem.ions.species.front()->n_proj(), 3);
    if (c.style)
    {
        ws.nspin = 2;
        ws.rho_spin_G.resize(2);
        ws.rho_spin_G[0] = (c.style == 2 ? 1. : .65) * ws.rho_G;
        ws.rho_spin_G[1] = (c.style == 2 ? 0. : .35) * ws.rho_G;
    }
    // Stale last-k orbital/potential scratch must neither be treated as the
    // accepted all-k eigenset nor be overwritten during derivative extraction.
    ws.wfc = xt::ones<Complex>({static_cast<std::size_t>(1), static_cast<std::size_t>(1)});
    ws.eigenvalues = xt::ones<AccReal>({static_cast<std::size_t>(1)});
    ws.V_H_G.fill(7);
    ws.V_xc_G.fill(-5);
    // These stale caches are audit sentinels, not initialized physical inputs.
    ws.rho_G_old.fill(Complex(.75, -.25));
    ws.V_eff_G.fill(Complex(1.25, -.5));
    const auto rho = ws.rho_G;
    const auto old = ws.rho_G_old;
    const auto vh = ws.V_H_G;
    const auto vxc = ws.V_xc_G;
    const auto veff = ws.V_eff_G;
    const auto coeff = ws.wfc;
    const auto eigenvalues = ws.eigenvalues;
    const auto spin_rho = ws.rho_spin_G;
    const auto* binding = ws.gvec;
    const auto* fft = ws.fft.get();
    const int ng = ws.n_g;
    cpu::pw::PWResult reference;
    reference.energy = 17;
    reference.energy_ha = 8.5;
    reference.iterations = 7;
    reference.converged = false;
    reference.e_fermi = .2;
    reference.e_entropy = -.4;
    reference.n_elec_occ = 6.25;
    reference.magnetization = .3;
    reference.n_kpts = 11;
    reference.n_kpts_local = 3;
    const auto state = extract_final_bands(problem.grid(), problem.ions, problem.mesh, ws.density(), ws.wfc,
                                           // Empty beta: a ten-band window, so the solved set never ends inside
                                           // the near-degenerate beta cluster above the eighth band at K2.
                                           method, reference, c.style == 2 ? 10 : 6);
    expect_same_result(state.reference_result, reference);
    EXPECT_EQ(state.reference_density_G, std::vector<Complex>(rho.begin(), rho.end()));
    ASSERT_EQ(state.reference_spin_density_G.size(), spin_rho.size());
    for (std::size_t spin = 0; spin < spin_rho.size(); ++spin)
    {
        EXPECT_EQ(state.reference_spin_density_G[spin],
                  std::vector<Complex>(spin_rho[spin].begin(), spin_rho[spin].end()));
    }
    EXPECT_EQ(ws.gvec, binding);
    EXPECT_EQ(ws.fft.get(), fft);
    EXPECT_EQ(ws.n_g, ng);
    expect_same_array(ws.rho_G, rho);
    expect_same_array(ws.rho_G_old, old);
    expect_same_array(ws.V_H_G, vh);
    expect_same_array(ws.V_xc_G, vxc);
    expect_same_array(ws.V_eff_G, veff);
    expect_same_array(ws.wfc, coeff);
    expect_same_array(ws.eigenvalues, eigenvalues);
    ASSERT_EQ(ws.rho_spin_G.size(), spin_rho.size());
    for (std::size_t s = 0; s < spin_rho.size(); ++s)
        expect_same_array(ws.rho_spin_G[s], spin_rho[s]);

    const int nk = c.mesh * c.mesh * c.mesh;
    ASSERT_EQ(state.local_blocks.size(), std::size_t(nk * (c.style ? 2 : 1)));
    const bool empty_fixed = c.style == 2 && c.smearing == electronic::Smearing::none;
    EXPECT_EQ(state.local_band_solves, nk * (c.style && !empty_fixed ? 2 : 1));
    EXPECT_EQ(state.fixed_spin_occupations.has_value(), c.style && c.smearing == electronic::Smearing::none);
    if (c.style)
    {
        EXPECT_EQ(state.minority.empty(), empty_fixed);
    }
    std::array<double, 2> electrons{};
    double min_f = 0;
    for (const auto& block : state.local_blocks)
    {
        ASSERT_GE(block.ik, 0);
        ASSERT_LT(block.ik, nk);
        EXPECT_DOUBLE_EQ(block.k_weight, problem.mesh.kg.weights[block.ik]);
        ASSERT_EQ(block.occupations.size(), block.epsilon_ha.size());
        if (c.style && c.smearing != electronic::Smearing::none)
        {
            expect_published_spectrum(state, block, nk);
        }
        else
        {
            EXPECT_TRUE(state.eigenvalues_ha.empty());
            EXPECT_TRUE(state.occupations.empty());
        }
        ASSERT_EQ(block.coefficients.dimension(), 2);
        EXPECT_EQ(block.coefficients.shape(0), block.occupations.size());
        EXPECT_EQ(block.coefficients.shape(1), problem.mesh.gv_k[block.ik].g.size());
        EXPECT_TRUE(std::ranges::is_sorted(block.epsilon_ha));
        expect_orthonormal(block);
        if (c.style == 1 && c.smearing == electronic::Smearing::fermi_dirac)
        {
            EXPECT_FALSE(state.fixed_spin_occupations.has_value());
            const double charge = expect_fermi_dirac(block, state.auxiliary_mu_ha, method.degauss() * .5);
            if (nk == 1)
            {
                ASSERT_EQ(state.orbital_spin_density_G.size(), 2);
                EXPECT_NEAR(state.orbital_spin_density_G[block.spin][0].real() * ws.omega, charge, 1e-9);
            }
        }
        for (auto f : block.occupations)
        {
            electrons.at(block.spin) += block.k_weight * f;
            min_f = std::min(min_f, f);
        }
        if (c.smearing == electronic::Smearing::none)
        {
            for (std::size_t b = 0; b < block.occupations.size(); ++b)
                EXPECT_DOUBLE_EQ(block.occupations[b], b < std::size_t(c.style == 2 ? 8 : 4) ? (c.style ? 1 : 2) : 0);
        }
    }
    const double number = electrons[0] + electrons[1];
    EXPECT_NEAR(number, 8, 1e-7);
    EXPECT_NEAR(state.auxiliary_electron_count, number, 1e-10);
    EXPECT_LT(state.max_local_eigen_residual_ha, 1e-8);
    ASSERT_EQ(state.orbital_density_G.size(), problem.gv0.g.size());
    EXPECT_NEAR(state.orbital_density_G[0].real() * ws.omega, 8, 1e-7);
    expect_spin_density(c, state, electrons, ws.omega);
    if (c.smearing == electronic::Smearing::none && c.style && c.padded && c.mesh == 1)
    {
        // Fixed spins have a separate seed per occupied channel. An empty
        // minority has no trial and must still integrate to zero electrons.
        std::vector<xt::xarray<Complex>> trials(2);
        for (const auto& block : state.local_blocks)
        {
            if (!block.occupations.empty())
                trials[block.spin] = block.coefficients;
        }
        const auto seeded = extract_final_bands(problem.grid(), problem.ions, problem.mesh, ws.density(), ws.wfc,
                                                method, reference, c.style == 2 ? 10 : 6, trials);
        EXPECT_EQ(seeded.local_band_solves, c.style == 2 ? 1 : 2);
        expect_spin_density(c, seeded, electrons, ws.omega);
    }
    if (c.smearing == electronic::Smearing::methfessel_paxton && c.style == 2)
    {
        std::vector<xt::xarray<Complex>> seeds(2 * static_cast<std::size_t>(nk));
        for (const auto& block : state.local_blocks)
            seeds[block.spin * nk + block.ik] = block.coefficients;
        const auto solve = [&] {
            return extract_final_bands(problem.grid(), problem.ions, problem.mesh, ws.density(), ws.wfc, method,
                                       reference, 10, seeds);
        };
        const auto seeded = solve();
        EXPECT_EQ(seeded.local_band_solves, 2 * nk);
        EXPECT_LE(seeded.max_local_eigen_residual_ha, 1e-11);
        EXPECT_NEAR(seeded.auxiliary_magnetization, electrons[0] - electrons[1], 1e-9);
        for (const auto& block : seeded.local_blocks)
        {
            const auto& expected = seeds[block.spin * nk + block.ik];
            EXPECT_EQ(block.coefficients.shape(), expected.shape());
            for (int b = 0; b < 10; ++b)
            {
                EXPECT_NEAR(block.occupations[b], state.local_blocks[block.spin * nk + block.ik].occupations[b], 1e-9);
            }
        }
        seeds.back() = ws.wfc;
        EXPECT_THROW(solve(), std::invalid_argument);
        seeds.pop_back();
        EXPECT_THROW(solve(), std::invalid_argument);
    }
    expect_entropy(c, state, min_f);
}
std::vector<Case> cases()
{
    std::vector<Case> result;
    const char* names[] = {"Fixed", "FD", "MP", "Gaussian"};
    for (int mesh : {1, 2})
    {
        for (int style = 0; style < 3; ++style)
        {
            for (auto smearing : {electronic::Smearing::none, electronic::Smearing::fermi_dirac,
                                  electronic::Smearing::gaussian, electronic::Smearing::methfessel_paxton})
            {
                if (style == 2 && smearing == electronic::Smearing::fermi_dirac)
                    continue;
                result.push_back({mesh, style, smearing,
                                  std::string(style == 0   ? "RKS"
                                              : style == 1 ? "UKS"
                                                           : "EmptyBeta") +
                                      "_" + names[static_cast<int>(smearing)] + "_K" + std::to_string(mesh)});
                {
                    auto padded = result.back();
                    padded.name += "_Padded";
                    padded.padded = true;
                    result.push_back(std::move(padded));
                }
            }
        }
    }
    return result;
}
INSTANTIATE_TEST_SUITE_P(FrozenInput, PwFinalState, ::testing::ValuesIn(cases()),
                         [](const auto& p) { return p.param.name; });
} // namespace
