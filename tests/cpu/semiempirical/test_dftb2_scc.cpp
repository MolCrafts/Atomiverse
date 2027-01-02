/// @file tests/cpu/semiempirical/test_dftb2_scc.cpp
/// @brief Unit tests of the Γ charge loop of DFTB2 (src/cpu/semiempirical/dftb2_scc.cpp).

#include <array>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/dftb2_predictor_probe.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, RunRejectsOverfilledBasisBeforeDiagonalization)
{
    auto frame = qm::make_h2();
    frame.meta.get(kEnergy) = 123.0;
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, -4};
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 123.0);
    EXPECT_FALSE(method.converged());
    EXPECT_FALSE(std::isfinite(method.last_energy()));
}

TEST(DFTB2, RunClosedShellNeedsNoSpinConstants)
{
    auto f = qm::make_h2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    EXPECT_TRUE(d.spin_w_ha().empty());
    EXPECT_NO_THROW(d.calc_energy(f));
    EXPECT_TRUE(std::isfinite(d.last_energy()));
}

TEST(DFTB2, RunClosedShellIgnoresShellResolvedSpin)
{
    auto f = qm::make_h2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    d.set_spin({}, /*shell_resolved=*/true);
    EXPECT_NO_THROW(d.calc_energy(f));
}

// O2 has equal atomic spins already at the first iteration. Its opposite
// s and p residuals must still prevent convergence.
TEST(DFTB2, RunRejectsUnconvergedShellRedistribution)
{
    auto f = qm::make_o2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, /*shell_resolved=*/true);
    d.set_max_iter(1);
    qm::expect_throw_has<std::runtime_error>([&] { d.calc_energy(f); }, {"SCC did not converge"});
}

TEST(DFTB2, RunAcceptsOpenShellWithSpinConstants)
{
    auto f = qm::make_o2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, /*charge=*/0, /*multiplicity=*/3});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    EXPECT_FALSE(d.shell_resolved_spin());
    EXPECT_NO_THROW(d.calc_energy(f));
}

TEST(DFTB2, ForcesMatchesDftbPlusH2Energy)
{
    // Offline pin: DFTB+ 24.1 + mio-1-1 H2 @ 0.74 Å → -18.36635052 eV.
    // Unit tol is looser than the regression (1e-3).
    auto f = qm::make_h2(0.74);
    DFTB2 dftb = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    dftb.set_convergence(1e-8);
    dftb.calc_forces(f);
    constexpr double kPin = -18.36635052;
    EXPECT_NEAR(dftb.last_energy(), kPin, 5e-3);
}

#ifdef ATV_HAS_EVALUATE
TEST(DFTB2, EvaluateFindsMolecularNeighborsAcrossCellFace)
{
    // CO at the DFTB+ distance. The faces of the cell cut the bond in the last two positions.
    auto carbon_monoxide = [](double x) {
        auto frame = qm::make_h2(1.14);
        frame.box = cpu::Box::cubic(16.);
        frame.span(kAtom_x)[0] = x;
        frame.span(kAtom_x)[1] = x + 1.14;
        frame.span(kAtom_atomic_number)[0] = 6;
        frame.span(kAtom_atomic_number)[1] = 8;
        return frame;
    };
    auto shell = [] {
        DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
        method.set_shell_resolved_scc(true);
        return method;
    };
    auto hubbard = [&] {
        auto method = shell();
        std::array<double, 96> u{};
        u[8] = 4.;
        method.set_spin({}, false, u);
        return method;
    };
    auto radical = [] {
        DFTB2 method{DftbSkSet::ThreeOb, DftbBoundary::cluster, 1, 2};
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
        return method;
    };
    auto check = [&](const char* name, auto make) {
        SCOPED_TRACE(name);
        auto whole = carbon_monoxide(3.);
        auto direct = make();
        direct.set_convergence(1e-12);
        direct.set_max_iter(300);
        direct.calc_forces(whole);
        auto run = [&](double x, double reach) {
            auto frame = carbon_monoxide(x);
            auto method = make();
            method.set_convergence(1e-12);
            method.set_max_iter(300);
            cpu::Evaluate driver;
            driver.set_units("metal");
            driver.set_neighbor(cpu::NeighborList<>{reach, 0.1});
            driver.set_evaluator_ref(method);
            driver.run(frame);
            return frame;
        };
        for (auto [x, reach] : {std::pair{3., 2.}, {3., 18.}, {-.32, 2.}, {15.68, 2.}})
        {
            SCOPED_TRACE(x);
            const auto frame = run(x, reach);
            EXPECT_NEAR(frame.meta.get(kEnergy), whole.meta.get(kEnergy), 1e-9);
            // The driver sorts the atoms by position, so match them by element.
            const int swapped = frame.span(kAtom_atomic_number)[0] == 8;
            for (int i = 0; i < 2; ++i)
            {
                const int row = i ^ swapped;
                EXPECT_NEAR(frame.span(kAtom_charge)[row], whole.span(kAtom_charge)[i], 1e-9);
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                    EXPECT_NEAR(frame.span(key)[row], whole.span(key)[i], 1e-8);
            }
            EXPECT_ANY_THROW(run(x, 0.5));
        }
    };
    check("mio", [] { return DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster}; });
    check("3ob", [] { return DFTB2{DftbSkSet::ThreeOb, DftbBoundary::cluster}; });
    check("shell SCC", shell);
    check("shell SCC with Hubbard U", hubbard);
    check("3ob radical", radical);
    check("mio radical with on-site correction", [] {
        DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
        method.set_onsite_correction(
            std::vector<DftbOnsiteIntegral>{{6, {0, .04973, .04973, -.01203}, {0, .10512, .10512, .02643}},
                                            {8, {0, .08672, .08672, -.00523}, {0, .14969, .14969, .03834}}});
        return method;
    });
}
#endif

TEST(DFTB2, SetShellResolvedSccDetectsRedistributionAtFixedAtomicCharge)
{
    auto frame = qm::make_o2();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    method.set_max_iter(1);
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.calc_energy(frame);
    method.set_shell_resolved_scc(true);
    qm::expect_throw_has<std::runtime_error>([&] { method.calc_energy(frame); }, {"SCC did not converge"});
    EXPECT_TRUE(method.last_shell_populations().empty());
}

TEST(DFTB2, SetShellResolvedSccKeepsSeparateChargeAndSpinHistories)
{
    auto frame = qm::make_water();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
    method.set_shell_resolved_scc(true);
    method.set_convergence(1e-10);
    method.set_predictor(0);
    method.set_max_iter(200);
    for (bool resolved : {false, true})
    {
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa, resolved);
        for (int step = 0; step < 3; ++step)
        {
            method.calc_forces(frame);
            const auto& p = method.last_shell_populations();
            ASSERT_EQ(p.size(), 4u);
            EXPECT_NEAR(p[0] + p[1] + p[2] + p[3], 7., 1e-10);
            const auto& spin = method.last_mulliken_spin();
            ASSERT_EQ(spin.size(), 3u);
            EXPECT_NEAR(spin[0] + spin[1] + spin[2], 1., 1e-10);
        }
        EXPECT_EQ(method.last_scc_iterations(), 1);
    }
}

// DFTB+ 26.1, parser 12, mio-1-1 (H=s, C/O/N=p), neutral formamide
// in Angstrom below. Fermi 0 K, SCC tolerance 1e-10 e, ShellResolvedSCC
// Yes then No. detailed.out l-shell populations [e], results.tag
// mermin_energy [Ha], gross_atomic_charges [e] and forces [Ha/Bohr].
TEST(DFTB2, CalcForcesResolvesMioShellCharges)
{
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0., 0., 0.},      {1.22, .03, -.02},   {-.67, 1.17, .04},
                                 {-.54, -.96, .05}, {-1.68, 1.16, -.05}, {-.18, 2.05, .10}};
    constexpr double populations[] = {1.09425522, 2.50040953, 1.75296468, 4.72431045, 1.37492065,
                                      3.93949509, .99876647,  .82249226,  .79238565};
    constexpr double energies[] = {-8.52539278916349, -8.53026080765554};
    constexpr double charges[][6] = {{.40533525, -.47727513, -.31441574, .00123353, .17750774, .20761435},
                                     {.41674757, -.49372867, -.33897546, .01015430, .18753935, .21826290}};
    constexpr double forces[][6][3] = {{{.04332648333, .00438799860, .00316404756},
                                        {.01169263812, -.00885285797, -.00075730720},
                                        {-.03486287045, .00255327550, -.00004672073},
                                        {-.01942720762, -.01205225841, -.00208121276},
                                        {-.00744226924, .00542875028, .00122514675},
                                        {.00671322586, .00853509200, -.00150395362}},
                                       {{.04184755356, .00255280255, .00329784636},
                                        {.01127186668, -.00833028061, -.00073296396},
                                        {-.03421025209, .00217047184, -.00015266562},
                                        {-.01834490960, -.01088009835, -.00219086535},
                                        {-.00786826282, .00525407812, .00121217319},
                                        {.00730400427, .00923302645, -.00143352463}}};
    cpu::Frame frame(6);
    frame.box = cpu::Box::cubic(12.);
    for (int a = 0; a < 6; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = z[a];
        frame.span(kAtom_x)[a] = xyz[a][0];
        frame.span(kAtom_y)[a] = xyz[a][1];
        frame.span(kAtom_z)[a] = xyz[a][2];
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    for (int mode = 0; mode < 2; ++mode)
    {
        method.set_shell_resolved_scc(mode == 0);
        method.calc_forces(frame);
        EXPECT_LE(method.last_scc_residual(), method.tol());
        EXPECT_NEAR(method.last_energy(), energies[mode] * units::kHartreeInEv, 1e-5);
        const auto& p = method.last_shell_populations();
        ASSERT_EQ(p.size(), mode == 0 ? 9u : 0u);
        for (std::size_t i = 0; i < p.size(); ++i)
            EXPECT_NEAR(p[i], populations[i], 1e-5);
        const std::array components{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (int a = 0; a < 6; ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[a], charges[mode][a], 1e-5);
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(components[k][a], forces[mode][a][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4);
        }
        // For a cluster the stress is its molecular virial divided by
        // the chosen box volume. Contract the signed reference forces.
        const auto stress = method.calc_stress(frame);
        constexpr int axes[][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        for (std::size_t k = 0; k < stress.size(); ++k)
        {
            const auto [i, j] = axes[k];
            double virial = 0.;
            for (int a = 0; a < 6; ++a)
                virial += xyz[a][i] * forces[mode][a][j];
            EXPECT_NEAR(stress[k], virial * units::kHartreePerBohrInEvPerAngstrom / frame.box.volume(), 1e-5);
        }
    }
}

TEST(DFTB2, LaunchRequiresEveryDistinctMolecularPartner)
{
    // Two separated H2 molecules. A list covering both bonds still
    // misses their long-range SCC interaction. Check both directions.
    cpu::Frame frame(4);
    constexpr double x[]{0., .74, 30., 30.74};
    for (int a = 0; a < 4; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = 1;
        frame.span(kAtom_x)[a] = x[a];
    }
    cpu::FramePairs short_list(frame, 2., cpu::NeighborListMode::Full);
    cpu::FramePairs complete(frame, 32., cpu::NeighborListMode::Full);
    auto duplicate = *complete.context().runtime.md.full_pair_list;
    const int start = duplicate.firstneigh[3];
    ASSERT_EQ(duplicate.numneigh[3], 3);
    duplicate.neighbors[start] = duplicate.neighbors[start + 1];
    for (auto sk : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        DFTB2 method{sk, DftbBoundary::cluster};
        ASSERT_EQ(method.as_neighbor_consumer(), &method);
        cpu::Context ctx;
        method.build({ctx, frame});
        for (bool forces : {false, true})
        {
            auto launch = [&](const cpu::PairList* list) {
                ctx.md.full_pair_list = list;
                method.launch({ctx, frame, 0, 0, forces, false});
            };
            EXPECT_ANY_THROW(launch(nullptr));
            EXPECT_ANY_THROW(launch(short_list.context().runtime.md.full_pair_list));
            EXPECT_ANY_THROW(launch(&duplicate));
            EXPECT_EQ(method.last_scc_iterations(), 0);
            EXPECT_NO_THROW(launch(complete.context().runtime.md.full_pair_list));
        }
    }
}

TEST(DFTB2, LaunchShellSccRequiresFullMolecularRows)
{
    auto frame = qm::make_h2();
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_shell_resolved_scc(true);
    ASSERT_NE(method.as_neighbor_consumer(), nullptr);
    cpu::Context ctx;
    method.build({ctx, frame});
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    cpu::FramePairs short_list(frame, .5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    cpu::FramePairs full_list(frame, 1., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = full_list.context().runtime.md.full_pair_list;
    method.launch({ctx, frame});
    EXPECT_EQ(method.last_shell_populations().size(), 2u);
}

TEST(DFTB2, LaunchShellSccResolvesGhostOnlyRows)
{
    auto frame = qm::make_h2();
    frame.box = cpu::Box::cubic(16.);
    frame.span(kAtom_x)[0] = -.32;
    frame.span(kAtom_x)[1] = .42;
    cpu::FramePairs pairs(frame, 1., cpu::NeighborListMode::Full);
    auto ctx = pairs.context();
    const auto& list = *ctx.runtime.md.full_pair_list;
    ASSERT_EQ(ctx.frame.span(kAtom_image)(0, 0), -1);
    for (int i = 0; i < 2; ++i)
    {
        ctx.frame.span(kAtom_atomic_number)[i] = 1;
        ASSERT_EQ(list.numneigh[i], 1);
        ASSERT_GE(list.neighbors[list.firstneigh[i]], 2);
    }
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    method.set_shell_resolved_scc(true);
    method.build({ctx.runtime, ctx.frame});
    method.launch(ctx);
    EXPECT_EQ(ctx.frame.span(kAtom_image)(0, 0), -1);
    EXPECT_EQ(method.last_shell_populations().size(), 2u);

    auto& md = ctx.runtime.md;
    ASSERT_NE(md.image_owner, nullptr);
    std::vector<int> owners(md.image_owner, md.image_owner + md.image_owner_rows);
    md.image_owner = nullptr;
    EXPECT_THROW(method.launch(ctx), std::runtime_error);
    md.image_owner = owners.data();
    --md.image_owner_rows;
    EXPECT_THROW(method.launch(ctx), std::runtime_error);
    ++md.image_owner_rows;
    owners[list.neighbors[list.firstneigh[0]]] = 2;
    EXPECT_THROW(method.launch(ctx), std::runtime_error);
}

namespace
{
using Cartesian = std::array<double, 3>;

struct FieldResult
{
    double energy;
    std::vector<double> charges;
    std::vector<Cartesian> forces;

    void read(atv_test::Reference& in) { in(energy, charges, forces); }
};

// DFTB+ 26.1 (nompi build 101), parser 12, mio-1-1 then 3ob-3-1.
// Neutral singlets, 0 K, H=s, C/N/O=p, atomic SCC to 1e-11 e, 400 iterations.
// set_external_potential(V, grad V) in Ha and Ha/Bohr at the coordinates below [Å].
// get_energy, get_gross_charges and -get_gradients converted with
// 27.211386245988 eV/Ha and 1.8897261245650618 Bohr/Å.
TEST(DFTB2, SetExternalPotentialMatchesMolecularEnergyChargesAndForces)
{
    const auto pins = atv_test::Reference::load<std::array<FieldResult, 4>>("dftb2_external_potential");
    std::size_t index = 0;
    for (const auto set : {DftbSkSet::MioSketch, DftbSkSet::ThreeOb})
    {
        const auto check = [&](const std::vector<int>& species, const std::vector<Cartesian>& xyz) {
            SCOPED_TRACE(index);
            const auto& pin = pins.at(index++);
            const auto n = species.size();
            ASSERT_EQ(xyz.size(), n);
            ASSERT_EQ(pin.forces.size(), n);
            cpu::Frame frame(static_cast<int>(n));
            frame.box = cpu::Box::cubic(12.);
            std::vector<StorageReal> potential(n);
            std::vector<std::array<StorageReal, 3>> gradient(n);
            for (std::size_t a = 0; a < n; ++a)
            {
                const auto [x, y, z] = xyz[a];
                frame.span(kAtom_atomic_number)[a] = species[a];
                frame.span(kAtom_x)[a] = x;
                frame.span(kAtom_y)[a] = y;
                frame.span(kAtom_z)[a] = z;
                potential[a] = .10 * x - .08 * y + .06 * z + .04 * x * y + .03 * (z * z - x * x);
                gradient[a][0] = .10 + .04 * y - .06 * x;
                gradient[a][1] = -.08 + .04 * x;
                gradient[a][2] = .06 + .06 * z;
            }
            DFTB2 method{set, DftbBoundary::cluster};
            method.set_external_potential(potential, gradient);
            method.set_predictor(0);
            method.set_convergence(1e-11);
            method.set_max_iter(1);
            internal::Dftb2PredictorProbe::seed(method, frame, pin.charges);
            method.calc_forces(frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(method.last_energy(), pin.energy, 1e-5);
            const std::array force{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
            for (std::size_t a = 0; a < n; ++a)
            {
                EXPECT_NEAR(method.last_charges()[a], pin.charges[a], 1e-5);
                for (int k = 0; k < 3; ++k)
                    EXPECT_NEAR(force[k][a], pin.forces[a][k], 1e-4);
            }
        };
        check({8, 1, 1}, {{0, 0, 0}, {.757, 0, .586}, {-.742, .062, .612}});
        check({6, 8, 7, 1, 1, 1}, {{0, 0, 0},
                                   {1.22, .03, -.02},
                                   {-.67, 1.17, .04},
                                   {-.54, -.96, .05},
                                   {-1.68, 1.16, -.05},
                                   {-.18, 2.05, .10}});
    }
}

TEST(DFTB2, SetExternalPotentialReproducesAndAddsToUniformField)
{
    // H2+ perpendicular to the field. Both atoms see -0.08 eV and carry +0.5 e.
    auto frame = qm::make_h2(.8);
    frame.span(kAtom_y)[0] = 1.;
    frame.span(kAtom_y)[1] = 1.4;
    constexpr Cartesian field{.04, -.08, .08};
    const std::vector<StorageReal> v(2, -.08);
    const std::vector<std::array<StorageReal, 3>> g(2, {.04, -.08, .08});
    DFTB2 original{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
    original.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    original.set_external_potential(v, g);
    auto method = qm::one_cycle(std::move(original));
    ASSERT_EQ(method.external_potential(), v);
    ASSERT_EQ(method.external_potential_gradient(), g);
    method.calc_forces(frame);
    const double energy = method.last_energy();
    const Cartesian force{frame.span(kAtom_fx)[0], frame.span(kAtom_fy)[0], frame.span(kAtom_fz)[0]};
    const auto stress = method.calc_stress(frame);
    method.set_electric_field(field);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy() - energy, .08, 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fz)[0] - force[2], .04, 1e-10);
    method.set_external_potential(std::nullopt);
    EXPECT_FALSE(method.external_potential_gradient());
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_EQ(method.electric_field(), field);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_energy(), energy, 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], force[0], 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], force[1], 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], force[2], 1e-10);
    const auto uniform = method.calc_stress(frame);
    for (std::size_t i = 0; i < stress.size(); ++i)
        EXPECT_NEAR(stress[i], uniform[i], 1e-12);
}

TEST(DFTB2, SetExternalPotentialGradientChangeDropsOldPrediction)
{
    auto frame = qm::make_h2();
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    const std::vector<StorageReal> v(2, 0.);
    method.set_external_potential(v);
    method.set_predictor(0);
    method.calc_energy(frame);
    // A stale asymmetric guess cannot reach the symmetric solution in one cycle.
    internal::Dftb2PredictorProbe::seed(method, frame, std::array{.2, -.2});
    method.set_external_potential(v, std::vector<std::array<StorageReal, 3>>(2));
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(method.last_charges().empty());
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_charges()[0], 0., 1e-12);
    method.set_external_potential(std::nullopt);
    method.calc_forces(frame);
    auto fresh = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    fresh.calc_energy(frame);
    EXPECT_DOUBLE_EQ(method.last_energy(), fresh.last_energy());
}

TEST(DFTB2, LaunchExternalPotentialRequiresGradientsBeforePublication)
{
    auto frame = qm::make_h2();
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    const std::vector<StorageReal> v(2, 0.);
    method.set_external_potential(v);
    cpu::FramePairs pairs(frame, 1., cpu::NeighborListMode::Full);
    cpu::Context ctx;
    ctx.md.full_pair_list = pairs.context().runtime.md.full_pair_list;
    method.build({ctx, frame});
    method.launch({ctx, frame, 0, 0, false, false});
    ASSERT_TRUE(std::isfinite(method.last_energy()));
    frame.meta.get(kEnergy) = 123.;
    frame.span(kAtom_charge)[0] = .25;
    frame.span(kAtom_fx)[1] = 42.;
    EXPECT_THROW(method.launch({ctx, frame, 0, 0, true, false}), std::invalid_argument);
    EXPECT_THROW(method.launch({ctx, frame, 0, 0, false, true}), std::invalid_argument);
    EXPECT_THROW(method.calc_stress(frame), std::invalid_argument);
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_EQ(method.last_scc_iterations(), 0);
    EXPECT_EQ(frame.meta.get(kEnergy), 123.);
    EXPECT_EQ(frame.span(kAtom_charge)[0], .25);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 42.);
    method.set_external_potential(v, std::vector<std::array<StorageReal, 3>>(2));
    method.launch({ctx, frame});
    EXPECT_NE(frame.span(kAtom_fx)[1], 42.);
    auto water = qm::make_water();
    EXPECT_THROW(method.calc_energy(water), std::invalid_argument);
    EXPECT_THROW(method.td_casida(water, 1), std::invalid_argument);
    EXPECT_EQ(water.meta.get(kEnergy), 0.);
    EXPECT_TRUE(method.last_charges().empty());
    method.calc_forces(frame);
    EXPECT_EQ(method.last_charges().size(), 2u);
}

// DFTB+ 26.1, parser 12, molecular SCC 1e-10 e at 0 K, H=s, C/O=p.
// results.tag extrapolated0_energy, gross_atomic_charges and forces for each geometry
// below, in order: no field, ElectricField.External ±(0.04,-0.08,0.08) V/Å.
// Cartesian origin (0,0,0). Convert with 1.8897261245650618 Bohr/Å and
// 27.211386245988 eV/Ha. The bounds include SCC and interpolation error.
TEST(DFTB2, SetElectricFieldMatchesMolecularEnergyShiftsChargesAndForces)
{
    using Fields = std::array<FieldResult, 3>;
    const auto pins = atv_test::Reference::load<std::array<std::array<Fields, 3>, 2>>("dftb2_field");
    constexpr std::array sets{DftbSkSet::MioSketch, DftbSkSet::ThreeOb};
    constexpr std::array signs{0., 1., -1.};
    for (std::size_t set = 0; set < sets.size(); ++set)
    {
        SCOPED_TRACE(set);
        DFTB2 method{sets[set], DftbBoundary::cluster};
        method.set_convergence(1e-10);
        method.set_max_iter(300);
        const auto check = [&](const std::vector<int>& species, const std::vector<Cartesian>& xyz, const Fields& refs) {
            const auto n = species.size();
            ASSERT_EQ(xyz.size(), n);
            cpu::Frame frame(static_cast<int>(n));
            frame.box = cpu::Box::cubic(6.);
            for (std::size_t a = 0; a < n; ++a)
            {
                frame.span(kAtom_atomic_number)[a] = species[a];
                frame.span(kAtom_x)[a] = xyz[a][0];
                frame.span(kAtom_y)[a] = xyz[a][1];
                frame.span(kAtom_z)[a] = xyz[a][2];
            }
            std::optional<double> baseline;
            for (int state : {0, 1, 2, 0})
            {
                SCOPED_TRACE(state);
                const auto& pin = refs[state];
                const double sign = signs[state];
                method.set_electric_field({sign * .04, -sign * .08, sign * .08});
                method.calc_forces(frame);
                const double energy = method.last_energy();
                EXPECT_NEAR(energy, pin.energy, 1e-5);
                if (!baseline)
                    baseline = energy;
                EXPECT_NEAR(energy - *baseline, pin.energy - refs[0].energy, 1e-5);
                ASSERT_EQ(pin.charges.size(), n);
                ASSERT_EQ(pin.forces.size(), n);
                for (std::size_t a = 0; a < n; ++a)
                {
                    EXPECT_NEAR(frame.span(kAtom_charge)[a], pin.charges[a], 1e-5);
                    EXPECT_NEAR(frame.span(kAtom_fx)[a], pin.forces[a][0], 1e-4);
                    EXPECT_NEAR(frame.span(kAtom_fy)[a], pin.forces[a][1], 1e-4);
                    EXPECT_NEAR(frame.span(kAtom_fz)[a], pin.forces[a][2], 1e-4);
                }
                // At fixed laboratory field, affine strain gives sym(F R^T)/volume.
                const auto stress = method.calc_stress(frame);
                constexpr std::array<int, 6> row{0, 1, 2, 0, 0, 1};
                constexpr std::array<int, 6> col{0, 1, 2, 1, 2, 2};
                for (int v = 0; v < 6; ++v)
                {
                    const int i = row[v];
                    const int j = col[v];
                    double virial = 0.;
                    for (std::size_t a = 0; a < n; ++a)
                        virial += .5 * (pin.forces[a][i] * xyz[a][j] + pin.forces[a][j] * xyz[a][i]);
                    EXPECT_NEAR(stress[v], virial / frame.box.volume(), 1e-5);
                }
            }
        };
        std::vector<Cartesian> water{{0, 0, 0}, {.757, 0, .586}, {-.742, .062, .612}};
        check({8, 1, 1}, water, pins[set][0]);
        check({6, 8}, {{.2, .3, -.5}, {1.23, .02, -.11}}, pins[set][1]);
        auto dimer = water;
        for (auto [x, y, z] : water)
            dimer.push_back({x + 1.98, y + .1, z + 2.02});
        check({8, 1, 1, 8, 1, 1}, dimer, pins[set][2]);
    }
}
} // namespace

TEST(DFTB2, SetElectricFieldUsesFixedOriginForOpenShellIon)
{
    // H2+ has total force Q E. Translating along y changes the potential
    // energy by -Q E_y dy while the internuclear separation stays fixed.
    auto frame = qm::make_h2(1.05);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 1, 2};
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_convergence(1e-10);
    method.set_electric_field({.04, -.08, .08});
    method.calc_forces(frame);
    const double before = method.last_energy();
    EXPECT_NEAR(frame.span(kAtom_fx)[0] + frame.span(kAtom_fx)[1], .04, 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fy)[0] + frame.span(kAtom_fy)[1], -.08, 1e-10);
    EXPECT_GT(frame.span(kAtom_charge)[1], frame.span(kAtom_charge)[0]);
    frame.span(kAtom_y)[0] = frame.span(kAtom_y)[1] = 2.;
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_energy() - before, .16, 1e-10);
}

TEST(DFTB2, CalcForcesThermalTripletWithFullAlphaAndEmptyBeta)
{
    auto frame = qm::make_h2();
    DFTB2 method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3, 5000});
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.calc_forces(frame);
    // Two spatial orbitals leave exactly one determinant with M_S = 1.
    const auto occ = method.last_occupations();
    ASSERT_EQ(occ.size(), 4u);
    EXPECT_EQ(occ[0], 1.);
    EXPECT_EQ(occ[1], 1.);
    EXPECT_EQ(occ[2], 0.);
    EXPECT_EQ(occ[3], 0.);
    EXPECT_EQ(method.last_entropy(), 0.);
    EXPECT_EQ(method.last_internal_energy(), method.last_energy());
    EXPECT_TRUE(std::isfinite(frame.span(kAtom_fx)[0]));
}

namespace
{
struct ThermalSpinRow
{
    double free_ev;
    std::vector<double> charges, spins, occupations;
    std::vector<std::array<double, 3>> forces;
    void read(atv_test::Reference& in) { in(free_ev, charges, spins, occupations, forces); }
};
} // namespace

// DFTB+ 26.1, mio-1-1, neutral NO doublet and CH2 triplet, coordinates below
// in Å. Collinear spin with 1 and 2 fixed unpaired electrons, ShellResolvedSpin=No,
// W(H,C,N,O) = (-.072,-.023,-.026,-.028) Ha. Fermi kBT in Ha, SCC 1e-9 e.
// results.tag mermin_energy, gross_atomic_charges, gross_atomic_spins,
// number_of_electrons, filling and forces.
// 27.211386245988 eV/Ha and 1.8897261245650618 Bohr/Å. Seed the predictor
// from the reference charges and spins so only one SCC cycle is needed.
TEST(DFTB2, CalcForcesFermiFillsEachSpinAtFixedMultiplicity)
{
    const auto rows = atv_test::Reference::load<std::array<ThermalSpinRow, 4>>("dftb2_spin_fermi");
    auto no = qm::make_o2(.96);
    no.span(kAtom_atomic_number)[0] = 7;
    no.span(kAtom_mass)[0] = 14.007;
    no.span(kAtom_y)[1] = .72;
    auto ch2 = qm::make_water();
    ch2.span(kAtom_atomic_number)[0] = 6;
    ch2.span(kAtom_mass)[0] = 12.011;
    ch2.span(kAtom_x)[1] = 1.08;
    ch2.span(kAtom_y)[1] = .08;
    ch2.span(kAtom_z)[1] = -.02;
    ch2.span(kAtom_x)[2] = -.63;
    ch2.span(kAtom_y)[2] = .94;
    ch2.span(kAtom_z)[2] = .11;
    std::size_t index = 0;
    for (auto* frame : {&no, &ch2})
    {
        const bool doublet = frame == &no;
        const int bands = doublet ? 8 : 6;
        for (double temperature : {5000., 20000.})
        {
            SCOPED_TRACE(index);
            const auto& row = rows[index++];
            DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, doublet ? 2 : 3, temperature};
            method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
            method.set_predictor(0);
            method.set_convergence(1e-9);
            method.set_max_iter(1);
            // The 5000 K CH2 reference misses 5.37e-9 alpha electrons,
            // more than the SCC tolerance. Project only the initial guess
            // onto the exact totals with an equal correction per AO.
            auto charges = row.charges;
            auto spins = row.spins;
            const double charge_error = std::accumulate(charges.begin(), charges.end(), 0.);
            const double spin_error = std::accumulate(spins.begin(), spins.end(), 0.) - (method.multiplicity() - 1);
            for (std::size_t i = 0; i < charges.size(); ++i)
            {
                const double weight = (frame->span(kAtom_atomic_number)[i] == 1 ? 1. : 4.) / bands;
                charges[i] -= charge_error * weight;
                spins[i] -= spin_error * weight;
            }
            internal::Dftb2PredictorProbe::seed(method, *frame, charges, spins);
            method.calc_forces(*frame);
            ASSERT_EQ(method.last_scc_iterations(), 1);
            EXPECT_NEAR(method.last_energy(), row.free_ev, 1e-5);
            const auto occ = method.last_occupations();
            ASSERT_EQ(occ.size(), 2u * bands);
            ASSERT_EQ(row.occupations.size(), occ.size());
            EXPECT_NEAR(std::accumulate(occ.begin(), occ.begin() + bands, 0.), doublet ? 6. : 4., 1e-5);
            EXPECT_NEAR(std::accumulate(occ.begin() + bands, occ.end(), 0.), doublet ? 5. : 2., 1e-5);
            for (std::size_t i = 0; i < occ.size(); ++i)
                EXPECT_NEAR(occ[i], row.occupations[i], 1e-5) << i;
            const std::array force{frame->span(kAtom_fx), frame->span(kAtom_fy), frame->span(kAtom_fz)};
            for (std::size_t i = 0; i < row.charges.size(); ++i)
            {
                EXPECT_NEAR(method.last_charges()[i], row.charges[i], 1e-5);
                EXPECT_NEAR(method.last_mulliken_spin()[i], row.spins.at(i), 1e-5);
                for (std::size_t k = 0; k < 3; ++k)
                    EXPECT_NEAR(force[k][i], row.forces.at(i)[k], 1e-4) << i << "," << k;
            }
        }
    }
}

// DFTB+ 26.1, mio-1-1 v1.1.0, neutral clusters at 0 K, SCCTolerance=1e-10 e,
// atomic SCC, MaxAngularMomentum H=s, C/N/O=p and P/S=d. Coordinates in
// Angstrom converted to Bohr. results.tag mermin_energy, gross_atomic_charges
// and forces converted to eV, e and eV/Angstrom. The cluster stress is the
// virial of these signed reference forces divided by the box volume.
TEST(DFTB2, CalcForcesMioPhosphorusAndSulfur)
{
    struct Atom
    {
        int z;
        double xyz[3];
        double charge;
        double force[3];
    };
    auto check = [](double energy, const std::vector<Atom>& atoms) {
        cpu::Frame frame(static_cast<int>(atoms.size()));
        frame.box = cpu::Box::cubic(12.);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = atoms[i].z;
            frame.span(kAtom_x)[i] = atoms[i].xyz[0];
            frame.span(kAtom_y)[i] = atoms[i].xyz[1];
            frame.span(kAtom_z)[i] = atoms[i].xyz[2];
        }
        DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
        method.set_convergence(1e-10);
        method.set_max_iter(300);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), energy, 1e-5);
        const std::array components{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[i], atoms[i].charge, 1e-5);
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(components[k][i], atoms[i].force[k], 1e-4);
        }
        const auto stress = method.calc_stress(frame);
        constexpr int axes[][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        for (std::size_t k = 0; k < stress.size(); ++k)
        {
            const auto [i, j] = axes[k];
            double virial = 0.;
            for (const auto& a : atoms)
                virial += a.xyz[i] * a.force[j];
            EXPECT_NEAR(stress[k], virial / frame.box.volume(), 1e-5);
        }
    };
    check(-77.5804335353275,
          {
              {15, {0.03, 0.01, -0.04}, -0.08058808279, {-0.97050756806, -0.23258410212, 1.27007465576}},
              {1, {1.39, 0.2, 0.13}, 0.03593941369, {0.94100571395, 0.14613243519, -0.05169171190}},
              {1, {-0.33, 1.36, 0.17}, 0.02911641004, {-0.02629610545, 0.33046307535, -0.32825444846}},
              {1, {-0.18, -0.21, 1.4}, 0.01553225906, {0.05579795956, -0.24401140843, -0.89012849540}},
          });
    check(-85.7339957743353,
          {
              {1, {0.15, -1.31, 0.2}, 0.14804443589, {-0.19411113255, -0.07340303019, 0.04025930223}},
              {16, {0.01, 0.02, 0.05}, -0.30091093540, {-0.64187151425, -0.27347243427, 0.13710709310}},
              {1, {1.29, 0.23, -0.18}, 0.15286649951, {0.83598264680, 0.34687546446, -0.17736639533}},
          });
    check(-377.1440823293518,
          {
              {15, {0.03, 0.01, -0.04}, 0.90328792250, {1.14643919620, -1.63748382418, 2.34160898053}},
              {16, {1.08, 1.2, 1.1}, -0.66593524217, {1.33941361135, 0.97503764985, 0.88420837559}},
              {8, {-0.94, -0.91, 0.9}, -0.34399867934, {1.24429026805, -0.51137137419, -1.29529518824}},
              {6, {-2.26, -0.51, 1.2}, 0.05489034530, {-0.25893918142, 0.23377544297, 0.04088014575}},
              {7, {-0.92, 0.98, -0.97}, -0.47136928537, {-0.68527220294, 0.18439015970, -1.57258500269}},
              {1, {0.86, -0.87, -0.82}, -0.05316545741, {-0.61315368324, -0.24794133888, -0.08297707674}},
              {1, {-2.92, -1.34, 0.98}, 0.04618280794, {-0.59571629523, -0.50729755544, -0.10697387124}},
              {1, {-2.54, 0.35, 0.58}, 0.03691711221, {-0.32000937394, 0.21219504756, 0.15350318578}},
              {1, {-2.33, -0.27, 2.26}, 0.06527692216, {-0.10871954477, 0.22141281272, 0.44002590532}},
              {1, {-1.88, 0.75, -1.11}, 0.20209220355, {-1.15426718575, -0.03431166282, -0.58497670863}},
              {1, {-0.65, 1.94, -1.04}, 0.22582135063, {0.00593439170, 1.11159464269, -0.21741874541}},
          });
    check(-268.5452699523557,
          {
              {1, {0.1, 1.27, 0.33}, 0.16446510428, {-1.27388164085, 1.19442358150, 0.30289893593}},
              {16, {0, 0, 0}, -0.16277271619, {-0.35209617260, -0.34515139322, -0.36840446976}},
              {16, {2.04, 0.18, 0.01}, -0.12572881003, {0.82038995035, -0.56140884213, -1.54319049248}},
              {15, {2.53, -0.42, 1.98}, 0.08350174876, {-0.11444602426, -0.13910471043, 1.91139390625}},
              {15, {4.73, -0.33, 1.78}, -0.04034665576, {0.96855847504, 0.15534998382, -0.05143374733}},
              {1, {2.42, -1.84, 1.95}, 0.02681188315, {-0.06830806047, -0.31103971392, -0.27690240800}},
              {1, {4.86, 0.94, 2.41}, 0.02478458688, {0.12047731593, 0.15301548261, -0.04157940336}},
              {1, {5.1, -1.05, 2.95}, 0.02928485890, {-0.10069384313, -0.14608438824, 0.06721767875}},
          });
}

TEST(DFTB2, LaunchMioSulfurNeedsFullMolecularRows)
{
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(12.);
    frame.span(kAtom_atomic_number)[0] = 16;
    frame.span(kAtom_atomic_number)[1] = frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[1] = 1.34;
    frame.span(kAtom_y)[2] = 1.31;
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    cpu::Context ctx;
    method.build({ctx, frame});
    ASSERT_NE(method.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(method.neighbor_list_mode(), cpu::NeighborListMode::Full);
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    cpu::FramePairs short_list(frame, 1.5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(method.launch({ctx, frame}), std::invalid_argument);
    cpu::FramePairs full_list(frame, 2., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = full_list.context().runtime.md.full_pair_list;
    method.launch({ctx, frame});
    EXPECT_TRUE(method.converged());
}
