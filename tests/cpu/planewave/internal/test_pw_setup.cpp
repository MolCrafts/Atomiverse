/// @file tests/cpu/planewave/internal/test_pw_setup.cpp
/// @brief Unit tests of the free functions of cpu/planewave/internal/
///        pw_setup.h: `iteration_energy`, `collinear_occupations`, `nc_vloc_to_gspace`,
///        `setup_kb_projectors`, `setup_pw_problem_fixed_basis`,
///        `compact_band_grid` and `is_gamma_only`.
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/pw_species.h"
#include "atomiverse/cpu/planewave/internal/pw_radial_derivatives.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/electronic/norm_conserving_potential.h"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace
{
namespace pwt = atv_test::planewave;
} // namespace

TEST(PwSetup, SetupKbProjectorsRetainsEmptySlotsForBareIons)
{
    NcPotentialData ion(cpu::pw::CoulombIon{1});
    KBProjectors panels;
    const std::vector<Vec3> positions{{0, 0, 0}, {1, 0, 0}};
    setup_kb_projectors(panels, {}, ion, positions, 64);
    ASSERT_EQ(panels.size(), positions.size());
    EXPECT_TRUE(panels[0].empty());
    EXPECT_TRUE(panels[1].empty());
    ion.rho_core.push_back(1);
    EXPECT_THROW(setup_kb_projectors(panels, {}, ion, positions, 64), std::invalid_argument);
}

TEST(PwSetup, SetupPwProblemPhasesBareIonsAndSeedsOnlyUniformCharge)
{
    const std::array<std::shared_ptr<const electronic::NormConservingPotential>, 1> ions{
        std::make_shared<cpu::pw::CoulombIon>(1)};
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(4);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    PWSetup setup;
    PWWorkspace ws;
    setup_pw_problem(frame, ions, 5, {{2, 1, 1}, true, false}, setup, ws);
    EXPECT_EQ(setup.ions.n_elec, 2);
    EXPECT_EQ(setup.V_loc_G[0], std::complex<AccReal>{});
    EXPECT_NEAR(std::abs(ws.rho_G[0] * ws.omega - 2.), 0, 1e-14);
    // Point ions at fractional x = 0 and 1/4 give S(G) = 1 + (-i)^h.
    for (int i = 1; i < setup.gv0.count(); ++i)
    {
        const auto phase = std::polar(1., -pwt::kPi * setup.gv0.h[i] / 2);
        const double scale = -4 * pwt::kPi / (ws.omega * setup.gv0.g[i].norm_squared());
        EXPECT_NEAR(std::abs(setup.V_loc_G[i] - scale * (1. + phase)), 0, 1e-13);
        EXPECT_EQ(ws.rho_G[i], std::complex<AccReal>{});
    }
    ASSERT_EQ(setup.mesh.kb_proj_k.size(), 2u);
    for (const auto& panels : setup.mesh.kb_proj_k)
    {
        ASSERT_EQ(panels.size(), 2u);
        EXPECT_TRUE(panels[0].empty());
        EXPECT_TRUE(panels[1].empty());
    }
}

TEST(PwSetup, SetupPwProblemFixedBasisKeepsBareAndSmoothProjectorsSeparate)
{
    const std::array<std::shared_ptr<const electronic::NormConservingPotential>, 2> providers{
        std::make_shared<cpu::pw::CoulombIon>(1), std::make_shared<pwt::SampledNc>()};
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(4);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i + 1;
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    PWSetup setup;
    PWWorkspace ws;
    setup_pw_problem(frame, providers, 5, {}, setup, ws);
    frame.box = cpu::Box::cubic(4.1);
    PWSetup strained;
    PWWorkspace sample;
    setup_pw_problem_fixed_basis(frame, setup.strain_reference(), 5, strained, sample);
    EXPECT_EQ(strained.ions.species, setup.ions.species);
    EXPECT_EQ(strained.ions.n_elec, 3);
    const auto& panels = strained.mesh.kb_proj_k.at(0);
    EXPECT_TRUE(panels.at(0).empty());
    EXPECT_EQ(panels.at(1).size(), 1u);
}

TEST(PwSetup, TranslationPeriodsRespectSpeciesAndWrappedSkewCoordinates)
{
    // Three copies along a and two along c, with one atom wrapped by -a.
    cpu::Frame frame(6);
    auto cell = Mat3::diagonal(6., 3., 4.);
    cell(0, 2) = 1.;
    frame.box.set_cell(cell);
    for (int i = 0; i < 6; ++i)
    {
        const int layer = i / 3;
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(2 * (i % 3) + .5 * layer - (i == 1 ? 6 : 0));
        frame.span(kAtom_y)[i] = 1;
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(2 * layer);
    }
    std::array<std::size_t, 6> species{};
    std::vector<int> rows;
    EXPECT_EQ(translation_periods(frame, species, rows), (std::array{3, 1, 2}));
    EXPECT_EQ(rows, std::vector<int>{0});
    species[3] = species[4] = species[5] = 1;
    EXPECT_EQ(translation_periods(frame, species, rows), (std::array{3, 1, 1}));
    EXPECT_EQ(rows, (std::vector<int>{0, 3}));
    frame.span(kAtom_z)[5] += .25;
    EXPECT_EQ(translation_periods(frame, species, rows), (std::array{1, 1, 1}));
    EXPECT_TRUE(rows.empty());
}

TEST(PwSetup, SeedStrainedSpinDensityMatchesMillerIndicesAndScalesVolume)
{
    PWSetup reference;
    PWSetup strained;
    reference.ions.vol_bohr = 8;
    strained.ions.vol_bohr = 16;
    reference.gv0.g.resize(2);
    reference.gv0.h = {0, 1};
    reference.gv0.k = reference.gv0.l = {0, 0};
    strained.gv0.g.resize(3);
    strained.gv0.h = {1, 0, 1};
    strained.gv0.k = {0, 0, 1};
    strained.gv0.l = {0, 0, 0};
    PWWorkspace initial;
    PWWorkspace sample;
    using C = std::complex<AccReal>;
    initial.nspin = 2;
    initial.rho_spin_G = {xt::xarray<C>{C(.25), C(0, .1)}, xt::xarray<C>{C(-.01), C(0, -.02)}};
    sample.rho_G = xt::zeros<C>({3});
    sample.rho_spin_G.resize(2, sample.rho_G);
    seed_strained_spin_density(reference, initial.density(), strained, sample);
    EXPECT_EQ(sample.rho_spin_G[0][0], C(0, .05));
    EXPECT_EQ(sample.rho_spin_G[1][0], C(0, -.01));
    EXPECT_EQ(sample.rho_spin_G[1][1], C(-.005));
    EXPECT_EQ(sample.rho_G[1], C(.12));
    EXPECT_EQ(sample.rho_G[2], C{});
}

TEST(PwSetup, SeedGthSpinDensityAddsTranslatedGaussianAndKeepsCharge)
{
    const std::array<std::shared_ptr<const electronic::NormConservingPotential>, 1> potentials{
        std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")};
    PWSetup setup;
    setup.ions.vol_bohr = 10;
    setup.ions.atom_species = {0};
    setup.ions.positions = {{1., 0., 0.}};
    setup.gv0.g = {{0., 0., 0.}, {2., 0., 0.}};
    setup.gv0.ekin = {0, 2};
    PWWorkspace ws;
    ws.n_g = 2;
    ws.rho_G = xt::zeros<std::complex<AccReal>>({2});
    ws.rho_G[0] = .1;
    seed_gth_spin_density(setup, potentials, ws);
    EXPECT_EQ(ws.rho_G[0], std::complex<double>(.1));
    EXPECT_NEAR(std::abs(ws.rho_G[1] - std::polar(.1 * std::exp(-.72), -2.)), 0, 1e-15);
}

TEST(PwSetup, IterationEnergyUsesBothSpinChannelsForDoubleCounting)
{
    using Complex = std::complex<AccReal>;
    PWWorkspace ws;
    ws.n_g = 1;
    ws.nspin = 2;
    ws.rho_G = xt::xarray<Complex>{2.};
    ws.V_H_G = xt::xarray<Complex>{3.};
    ws.V_xc_G = xt::xarray<Complex>{17.}; // Last spin's scratch, not the spin sum.
    const std::array<Complex, 1> local{};
    ws.V_loc_G = local;
    ws.E_xc = 4.;
    ws.e_xc_int_spin = 5.;
    const auto spin = iteration_energy(ws, 100., 5., 2.);
    EXPECT_DOUBLE_EQ(spin.e_h, 6.);
    EXPECT_DOUBLE_EQ(spin.e_xc_int, 5.);
    EXPECT_DOUBLE_EQ(spin.e_one, 83.);
    EXPECT_DOUBLE_EQ(spin.total, 98.);
    ws.nspin = 1;
    const auto restricted = iteration_energy(ws, 100., 5., 2.);
    EXPECT_DOUBLE_EQ(restricted.e_xc_int, 68.);
    EXPECT_DOUBLE_EQ(restricted.total, 35.);
}

TEST(PwSetup, NcVlocToGspaceInterpolatesFourierJetValue)
{
    const auto data = pwt::gaussian_nc_data();
    constexpr double omega = 64;
    GVectorList gv;
    gv.g = {{0, 0, 0},  {.03, 0, 0}, {0, -.03, 0}, {0, 0, .0300000001},
            {.3, 0, 0}, {.7, 0, 0},  {1.3, 0, 0},  {3.1, 0, 0}};
    const auto normal = nc_vloc_to_gspace(data, gv, omega);
    for (int g = 0; g < gv.count(); ++g)
    {
        // QE-style table (radial_table.h): 4-point Lagrange at dq = .01,
        // error O(dq⁴ f⁗) ~ 1e-10 Ha for this smooth potential; G = 0 exact.
        EXPECT_NEAR(normal[g], nc_vloc_fourier_jet(data, gv.g[g].norm(), omega).value, g == 0 ? 1e-13 : 1e-8);
    }
}

namespace
{
/// Matrix element <q|V_NL|p> of the rotated projectors and of the full D
/// matrix with analytic Gaussian radial integrals.
std::array<double, 2> s_and_p_elements(const decltype(pwt::gaussian_kb())& data,
                                       const std::vector<KBProjector>& projectors, const Vec3& q, const Vec3& p, int g,
                                       int h, double omega)
{
    const double qn = q.norm();
    const double pn = p.norm();
    double cosine = 0;
    for (int axis = 0; axis < 3; ++axis)
        cosine += q[axis] * p[axis] / (qn * pn);
    double got = 0;
    double want = 0;
    for (int l = 0; l <= 1; ++l)
    {
        // Addition theorem sums all m analytically. At atom R=0,
        // (-i)^l phase cancels its conjugate in the KB operator.
        const double factor = 4 * M_PI / omega * (2 * l + 1) * (l == 0 ? 1.0 : cosine);
        for (const auto& projector : projectors)
        {
            if (projector.l == l)
                got += factor * projector.d * projector.f_G[g] * projector.f_G[h];
        }
        for (int i = 0; i < 5; ++i)
        {
            for (int j = 0; j < 5; ++j)
            {
                if (data.upf.kb[i].l == l && data.upf.kb[j].l == l)
                {
                    want += factor * data.upf.d_ij[5 * i + j] * pwt::gaussian_radial(l, data.alpha[i], qn) *
                            pwt::gaussian_radial(l, data.alpha[j], pn);
                }
            }
        }
    }
    return {got, want};
}
} // namespace

TEST(PwSetup, SetupKbProjectorsPreservesRotatedGaussianOperator)
{
    auto data = pwt::gaussian_kb();
    GVectorList gv;
    gv.g = {{0, 0, 0}, {0.3, -0.2, 0.1}, {1.1, 0.4, -0.3}, {2, -0.5, 0.8}};
    gv.kvec = {0.17, -0.1, 0.07}; // must use |k+G|, not |G|
    const std::vector<Vec3> positions{{0, 0, 0}};
    constexpr double omega = 64.0;     // Bohr^3, fixes full operator normalization
    constexpr double tolerance = 2e-6; // Ha, radial quadrature at dr=.001
    for (bool diagonal : {false, true})
    {
        SCOPED_TRACE(diagonal);
        if (diagonal)
        {
            for (int i = 0; i < 5; ++i)
            {
                for (int j = 0; j < 5; ++j)
                {
                    if (i != j)
                        data.upf.d_ij[5 * i + j] = 0;
                }
            }
        }
        std::vector<std::vector<KBProjector>> result;
        setup_kb_projectors(result, gv, data.upf, positions, omega);
        ASSERT_EQ(result.size(), 1u);
        ASSERT_EQ(result[0].size(), 5u);
        for (int ip = 0; ip < 5; ++ip)
        {
            EXPECT_EQ(result[0][ip].l, ip < 3 ? 0 : 1);
            ASSERT_EQ(result[0][ip].f_G.size(), gv.g.size());
        }
        double largest_error = 0;
        for (int g = 0; g < gv.count(); ++g)
        {
            for (int h = 0; h < gv.count(); ++h)
            {
                const auto [got, want] =
                    s_and_p_elements(data, result[0], gv.g[g] + gv.kvec, gv.g[h] + gv.kvec, g, h, omega);
                ASSERT_TRUE(std::isfinite(got));
                largest_error = std::max(largest_error, std::abs(got - want));
            }
        }
        EXPECT_LT(largest_error, tolerance);
    }
}

TEST(PwSetup, SetupKbProjectorsRejectsInvalidCouplingAndAngularMomentum)
{
    const auto original = pwt::gaussian_kb();
    GVectorList gv;
    gv.g = {{0, 0, 0}};
    const std::vector<Vec3> positions{{0, 0, 0}};
    std::vector<std::vector<KBProjector>> result;
    EXPECT_THROW(setup_kb_projectors(result, gv, original.upf, positions, 0), std::invalid_argument);
    EXPECT_THROW(setup_kb_projectors(result, gv, original.upf, positions, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
    auto invalid = original.upf;
    invalid.d_ij.pop_back();
    EXPECT_THROW(setup_kb_projectors(result, gv, invalid, positions, 64), std::invalid_argument);
    invalid.d_ij.clear();
    EXPECT_THROW(setup_kb_projectors(result, gv, invalid, positions, 64), std::invalid_argument);
    invalid = original.upf;
    invalid.d_ij[2] = 0.8; // asymmetric p-block
    EXPECT_THROW(setup_kb_projectors(result, gv, invalid, positions, 64), std::invalid_argument);
    invalid = original.upf;
    invalid.d_ij[1] = invalid.d_ij[5] = 0.25; // couples s and p
    EXPECT_THROW(setup_kb_projectors(result, gv, invalid, positions, 64), std::invalid_argument);
    invalid = original.upf;
    invalid.d_ij[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(setup_kb_projectors(result, gv, invalid, positions, 64), std::invalid_argument);
    invalid = original.upf;
    invalid.kb[0].l = 4;
    EXPECT_THROW(setup_kb_projectors(result, gv, invalid, positions, 64), std::invalid_argument);
}

TEST(PwSetup, SetupKbProjectorsUsesPositiveImaginaryCubicPhase)
{
    auto data = pwt::gaussian_nc_data();
    data.kb = {data.kb.back()};
    data.d_ij = {1};
    GVectorList modes;
    modes.g = {{0, 0, 1}};
    KBProjectors panels;
    setup_kb_projectors(panels, modes, data, {{0, 0, 0}}, 64);
    const auto& beta = panels[0][0].beta_G;
    ASSERT_EQ(beta.shape()[0], 7u);
    const auto expected = std::sqrt(7 * pwt::kPi) / 4 * pwt::gaussian_radial(3, 1.1, 1);
    EXPECT_NEAR(beta(3, 0).imag(), expected, 1e-11);
    EXPECT_DOUBLE_EQ(beta(3, 0).real(), 0);
}

TEST(PwSetup, SetupKbProjectorsIntegratesEachCompactPrefixToItsOwnEndpoint)
{
    NcPotentialData data;
    data.r = {0, .5, 1, 1.5, 2, 2.5, 3};
    data.rab.assign(data.r.size(), .5);
    data.kb = {{0, {0, .5, 1, 100, 100, 100, 100}, 3}, {0, {0, .5, 1, 1.5, 100, 100, 100}, 4}, {0, data.r, 7}};
    data.d_ij = {1, 0, 0, 0, 2, 0, 0, 0, 3};
    GVectorList gv;
    gv.g = {{0, 0, 0}};
    std::vector<std::vector<KBProjector>> result;
    setup_kb_projectors(result, gv, data, {{0, 0, 0}}, 64);
    double operator_value = 0;
    for (const auto& projector : result[0])
        operator_value += projector.d * projector.f_G[0] * projector.f_G[0];
    // beta=r gives integral r*beta dr = R^3/3 exactly. The short
    // projectors' trailing storage is outside their integration domain.
    const double want = std::pow(1.0 / 3.0, 2) + 2 * std::pow(1.125, 2) + 3 * 81;
    EXPECT_NEAR(operator_value, want, 1e-12);
}

namespace
{
/// Projector amplitudes [projector][m][mode] in a cell of 64 Bohr^3.
using CartesianProjectors = std::array<std::array<std::array<std::complex<double>, 5>, 7>, 8>;
CartesianProjectors cartesian_projectors(const NcPotentialData& data, const GVectorList& gv, const Vec3& atom)
{
    CartesianProjectors raw{};
    for (int i = 0; i < 8; ++i)
    {
        const int l = data.kb[i].l;
        const std::complex<double> il = pwt::minus_i_power(l);
        for (int g = 0; g < 5; ++g)
        {
            const auto q = gv.g[g] + gv.kvec;
            const auto jet = nc_projector_cartesian_jet(data, i, q);
            const std::complex<double> phase = std::polar(1., -q.dot(atom));
            for (int m = 0; m < jet.components; ++m)
                raw[i][m][g] = 4 * pwt::kPi / 8 * il * phase * jet.value[m];
        }
    }
    return raw;
}
} // namespace

TEST(PwSetup, SetupKbProjectorsMatchesCartesianJetsWithFullCoupling)
{
    using C = std::complex<double>;
    const std::array<Vec3, 5> modes{{{0, 0, 0}, {.3, -.2, .4}, {1.1, .4, -.7}, {-.7, .8, .2}, {.1, .9, -.3}}};
    const std::array<Vec3, 2> atoms{{{.2, .4, .7}, {1.1, -.3, .5}}};
    const auto data = pwt::gaussian_nc_data();
    GVectorList gv;
    gv.g.assign(modes.begin(), modes.end());
    const std::vector<Vec3> positions(atoms.begin(), atoms.end());
    for (const Vec3& k : {Vec3{0, 0, 0}, Vec3{.17, .05, -.08}})
    {
        gv.kvec = k;
        std::vector<std::vector<KBProjector>> normal;
        setup_kb_projectors(normal, gv, data, positions, 64);
        ASSERT_EQ(normal.size(), positions.size());
        for (std::size_t a = 0; a < positions.size(); ++a)
        {
            const auto raw = cartesian_projectors(data, gv, positions[a]);
            for (int g = 0; g < 5; ++g)
            {
                for (int h = 0; h < 5; ++h)
                {
                    C got{};
                    C want{};
                    for (const auto& projector : normal[a])
                    {
                        for (int m = 0; m < 2 * projector.l + 1; ++m)
                            got += projector.d * projector.beta_G(m, g) * std::conj(projector.beta_G(m, h));
                    }
                    for (int i = 0; i < 8; ++i)
                    {
                        for (int j = 0; j < 8; ++j)
                        {
                            if (data.kb[i].l != data.kb[j].l)
                                continue;
                            for (int m = 0; m < 2 * data.kb[i].l + 1; ++m)
                                want += raw[i][m][g] * data.d_ij[8 * i + j] * std::conj(raw[j][m][h]);
                        }
                    }
                    // Exact jets vs the interpolated radial table
                    // (dq⁴ error, ~1e-9 for these Gaussians).
                    EXPECT_NEAR(std::abs(got - want), 0, 1e-7);
                }
            }
        }
    }
}

TEST(PwSetup, SetupPwProblemExpandsOnlyDensitySphere)
{
    const std::shared_ptr<const electronic::NormConservingPotential> provider = std::make_shared<pwt::SampledNc>();
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    auto cell = cpu::Box::cubic(4).cell();
    cell(0, 1) = 0.4;
    frame.box = cpu::Box(cell);
    PWSetup base;
    PWSetup same;
    PWSetup dense;
    PWWorkspace ws;
    PWWorkspace same_ws;
    PWWorkspace dense_ws;
    const auto providers = std::span{&provider, 1};
    setup_pw_problem(frame, providers, 5, {{2, 2, 2}, true, false}, base, ws);
    setup_pw_problem(frame, providers, 5, {{2, 2, 2}, true, false}, same, same_ws, {}, 20);
    setup_pw_problem(frame, providers, 5, {{2, 2, 2}, true, false}, dense, dense_ws, {}, 40);
    EXPECT_EQ(base.gv0.ekin, same.gv0.ekin);
    EXPECT_GT(dense.gv0.count(), base.gv0.count());
    EXPECT_EQ(dense_ws.n_g, dense.gv0.count());
    EXPECT_EQ(dense_ws.rho_G.size(), dense.gv0.g.size());
    EXPECT_EQ(dense_ws.nr, dense.gv0.nx * dense.gv0.ny * dense.gv0.nz);
    EXPECT_EQ(dense_ws.nc, (dense.gv0.nx / 2 + 1) * dense.gv0.ny * dense.gv0.nz);
    ASSERT_EQ(base.mesh.gv_k.size(), dense.mesh.gv_k.size());
    for (std::size_t i = 0; i < base.mesh.gv_k.size(); ++i)
    {
        const auto& a = base.mesh.gv_k[i];
        const auto& b = dense.mesh.gv_k[i];
        EXPECT_EQ(a.h, b.h);
        EXPECT_EQ(a.k, b.k);
        EXPECT_EQ(a.l, b.l);
        EXPECT_EQ(a.ekin, b.ekin);
    }
    std::array grid{base.gv0.nx, base.gv0.ny, base.gv0.nz};
    EXPECT_THROW(setup_pw_problem(frame, providers, 5, {{2, 2, 2}, true, false}, same, same_ws, grid, 40),
                 std::invalid_argument);
    for (double cutoff : {40000., std::numeric_limits<double>::max()})
    {
        EXPECT_THROW(setup_pw_problem(frame, providers, 5, {{2, 2, 2}, true, false}, same, same_ws, {}, cutoff),
                     std::invalid_argument);
    }
}

TEST(PwSetup, SetupPwProblemRejectsInvalidExplicitGrid)
{
    const std::shared_ptr<const electronic::NormConservingPotential> provider = std::make_shared<pwt::SampledNc>();
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(4);
    PWSetup automatic;
    PWWorkspace automatic_ws;
    setup_pw_problem(frame, std::span{&provider, 1}, 5, {}, automatic, automatic_ws);
    const auto& gv = automatic.gv0;
    for (int axis = 0; axis < 3; ++axis)
    {
        SCOPED_TRACE(axis);
        std::array grid{gv.nx, gv.ny, gv.nz};
        grid[axis] -= 2;
        ASSERT_GT(grid[axis], 0);
        PWSetup setup;
        PWWorkspace workspace;
        EXPECT_THROW(setup_pw_problem(frame, std::span{&provider, 1}, 5, {}, setup, workspace, grid),
                     std::invalid_argument);
    }
    for (int extent : {0, 2, 17, 10000000})
    {
        PWSetup setup;
        PWWorkspace workspace;
        EXPECT_THROW(setup_pw_problem(frame, std::span{&provider, 1}, 5, {}, setup, workspace, {16, extent, 20}),
                     std::invalid_argument);
    }
}

TEST(PwSetup, PrepareBandWorkspacePreservesExplicitQuadrature)
{
    const std::shared_ptr<const electronic::NormConservingPotential> provider = std::make_shared<pwt::SampledNc>();
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(4);
    PWSetup setup;
    PWWorkspace full;
    PWWorkspace compact;
    setup_pw_problem(frame, std::span{&provider, 1}, 5, {{2, 2, 2}, true, false}, setup, full, {24, 28, 30});
    auto& bands = prepare_band_workspace(full, compact, setup.mesh.gv_k);
    EXPECT_EQ(&bands, &compact);
    EXPECT_EQ(bands.gvec, full.gvec);
    EXPECT_LT(bands.nr, full.nr);
    EXPECT_EQ((std::array{full.fft_nx, full.fft_ny, full.fft_nz}), (std::array{24, 28, 30}));
    PWWorkspace unused;
    EXPECT_EQ(&prepare_band_workspace(bands, unused, setup.mesh.gv_k), &bands);
}

TEST(PwSetup, SetupPwProblemAppliesExplicitGrid)
{
    const std::shared_ptr<const electronic::NormConservingPotential> provider = std::make_shared<pwt::SampledNc>();
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(4);
    PWSetup automatic;
    PWSetup explicit_grid;
    PWWorkspace automatic_ws;
    PWWorkspace explicit_ws;
    setup_pw_problem(frame, std::span{&provider, 1}, 5, {}, automatic, automatic_ws);
    EXPECT_FALSE(automatic.gv0.explicit_fft_grid);
    setup_pw_problem(frame, std::span{&provider, 1}, 5, {}, explicit_grid, explicit_ws, {16, 18, 20});
    EXPECT_TRUE(explicit_grid.gv0.explicit_fft_grid);
    EXPECT_EQ((std::array{explicit_grid.gv0.nx, explicit_grid.gv0.ny, explicit_grid.gv0.nz}), (std::array{16, 18, 20}));
    EXPECT_EQ((std::array{explicit_ws.fft_nx, explicit_ws.fft_ny, explicit_ws.fft_nz}), (std::array{16, 18, 20}));
    EXPECT_EQ(explicit_ws.nr, 16 * 18 * 20);
    EXPECT_EQ(explicit_grid.gv0.count(), automatic.gv0.count());

    // A strained fixed-basis copy keeps the explicit mesh.
    cpu::Frame strained = frame;
    strained.box = cpu::Box::cubic(4.1);
    PWSetup sample;
    PWWorkspace sample_ws;
    setup_pw_problem_fixed_basis(strained, explicit_grid.strain_reference(), 5, sample, sample_ws);
    EXPECT_TRUE(sample.gv0.explicit_fft_grid);
    EXPECT_EQ((std::array{sample.gv0.nx, sample.gv0.ny, sample.gv0.nz}), (std::array{16, 18, 20}));
    EXPECT_EQ((std::array{sample_ws.fft_nx, sample_ws.fft_ny, sample_ws.fft_nz}), (std::array{16, 18, 20}));
    EXPECT_EQ(sample_ws.nr, explicit_ws.nr);
}

TEST(PwSetup, SetupPwProblemFixedBasisReusesAdmittedRadialData)
{
    const auto provider = std::make_shared<pwt::SampledNc>();
    provider->core = {0, 0, 1, 0, 0};
    const std::shared_ptr<const electronic::NormConservingPotential> nc = provider;
    cpu::Frame frame(1);
    frame.block("atoms").insert(kAtomPwSpecies.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    frame.span(kAtomPwSpecies)[0] = 1;
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(4);
    PWSetup reference;
    PWWorkspace reference_ws;
    const std::array providers{
        std::shared_ptr<const electronic::NormConservingPotential>(std::make_shared<pwt::SampledNc>()), nc};
    setup_pw_problem(frame, providers, 5, {}, reference, reference_ws);
    ASSERT_EQ(provider->local_calls, 1);
    ASSERT_EQ(provider->projector_calls, 1);

    // Any accidental resampling would now throw. Geometry-only setup must
    // share the already admitted radial data and rebuild the changed volume.
    provider->incomplete = true;
    cpu::Frame strained = frame;
    strained.box = cpu::Box::cubic(4.1);
    PWSetup sample;
    PWWorkspace sample_ws;
    setup_pw_problem_fixed_basis(strained, reference.strain_reference(), 5, sample, sample_ws);
    EXPECT_EQ(provider->local_calls, 1);
    EXPECT_EQ(provider->projector_calls, 1);
    EXPECT_EQ(sample.ions.species, reference.ions.species);
    EXPECT_EQ(sample.ions.atom_species, (std::vector<std::size_t>{1}));
    EXPECT_EQ(sample.ions.n_elec, reference.ions.n_elec);
    EXPECT_NEAR(sample_ws.omega / reference_ws.omega, std::pow(4.1 / 4, 3), 1e-13);
    // The NLCC core is rebuilt on the strained cell from the shared radial
    // data: Ω ρ_c(0) = 4π ∫ r² ρ_c dr = 4π (2 · .5 · 1)/3 (Simpson) is invariant,
    // the finite-G form factors follow the new |G|.
    const auto zero = [](const PWSetup& setup) {
        for (std::size_t mode = 0; mode < setup.gv0.g.size(); ++mode)
        {
            if (setup.gv0.g[mode].norm() == 0)
                return mode;
        }
        throw std::logic_error("no G = 0 mode");
    };
    for (const auto& [setup, state] : {std::pair{&reference, &reference_ws}, std::pair{&sample, &sample_ws}})
    {
        ASSERT_EQ(state->core_G.size(), setup->gv0.g.size());
        EXPECT_NEAR(state->omega * state->core_G[zero(*setup)].real(), 4 * pwt::kPi / 3, 1e-12);
    }
    EXPECT_EQ(sample.ions.core.density().data(), sample_ws.core_G.data());

    strained.span(kAtom_atomic_number)[0] = 1;
    PWSetup rejected;
    PWWorkspace rejected_ws;
    rejected.ions.n_elec = 77;
    EXPECT_THROW(setup_pw_problem_fixed_basis(strained, reference.strain_reference(), 5, rejected, rejected_ws),
                 std::invalid_argument);
    EXPECT_EQ(rejected.ions.n_elec, 77);
    EXPECT_TRUE(rejected.ions.species.empty());
}

TEST(PwSetup, CompactBandGridTakesSmoothEvenLengthAboveTwiceTheExtent)
{
    GVectorList density;
    density.h = {-3, 0, 3};
    density.k = {-2, 0, 2};
    density.l = {-4, 0, 4};
    GVectorList sphere;
    sphere.h = {-1, 2}; // span 3 = density extent 3 → n ≥ 8
    sphere.k = {-3, 3}; // span 6 > 2 → n ≥ 14, next smooth even 16
    sphere.l = {0, 1};  // density extent 4 → n ≥ 10
    const std::array<GVectorList, 1> spheres{sphere};
    const auto grid = compact_band_grid(density, spheres, {24, 18, 10});
    EXPECT_EQ(grid[0], 8);
    EXPECT_EQ(grid[1], 16);
    // 10 is not shorter than the full z length: keep the full grid.
    EXPECT_EQ(grid[2], 10);
    // 14 is not 2·3·5-smooth and 16 exceeds a full length of 15.
    EXPECT_EQ(compact_band_grid(density, spheres, {24, 15, 12})[1], 15);
}

TEST(PwSetup, IsGammaOnlyAcceptsOnlyTheSingleZeroPoint)
{
    PWKMesh mesh;
    EXPECT_FALSE(is_gamma_only(mesh));
    mesh.gv_k.resize(1);
    EXPECT_TRUE(is_gamma_only(mesh));
    mesh.gv_k[0].kvec = Vec3{0, 0, 0.25};
    EXPECT_FALSE(is_gamma_only(mesh));
    mesh.gv_k[0].kvec = Vec3{};
    mesh.gv_k.resize(2);
    EXPECT_FALSE(is_gamma_only(mesh));
}

TEST(PwSetup, CollinearOccupationsSplitsByMultiplicity)
{
    using Pair = std::array<int, 2>;
    EXPECT_EQ(collinear_occupations(8, 1, "x"), (Pair{4, 4}));
    EXPECT_EQ(collinear_occupations(12, 3, "x"), (Pair{7, 5}));
    EXPECT_EQ(collinear_occupations(1, 2, "x"), (Pair{1, 0}));
    for (const auto& [electrons, multiplicity] : {Pair{8, 0}, Pair{8, 2}, Pair{1, 1}, Pair{1, 4}})
        EXPECT_THROW(collinear_occupations(electrons, multiplicity, "x"), std::invalid_argument);
}

TEST(PwSetup, SetupPwProblemFixedBasisKeepsOffsetsAndTransformsWavevectors)
{
    const std::shared_ptr<const electronic::NormConservingPotential> provider = std::make_shared<pwt::SampledNc>();
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 2;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(4);
    PWSetup base;
    PWSetup strained;
    PWWorkspace ws;
    PWWorkspace strained_ws;
    setup_pw_problem(frame, std::span{&provider, 1}, 5, {{2, 2, 3}, false, true, std::array{1, 0, 1}}, base, ws);
    // H^T k = 2π κ. Stretching x alone divides k_x by the stretch.
    auto cell = frame.box.cell();
    cell(0, 0) *= 1.01;
    frame.box.set_cell(cell);
    setup_pw_problem_fixed_basis(frame, base.strain_reference(), 5, strained, strained_ws);
    ASSERT_EQ(strained.mesh.gv_k.size(), 6u);
    EXPECT_EQ(strained.mesh.kg.weights, base.mesh.kg.weights);
    for (std::size_t i = 0; i < strained.mesh.gv_k.size(); ++i)
    {
        const auto& a = base.mesh.gv_k[i];
        const auto& b = strained.mesh.gv_k[i];
        EXPECT_EQ(a.h, b.h);
        EXPECT_EQ(a.k, b.k);
        EXPECT_EQ(a.l, b.l);
        for (int d = 0; d < 3; ++d)
        {
            EXPECT_EQ(strained.mesh.kg.kpoints[i][d], base.mesh.kg.kpoints[i][d]);
            EXPECT_NEAR(b.kvec[d], a.kvec[d] / (d == 0 ? 1.01 : 1.), 1e-13);
        }
    }
}
