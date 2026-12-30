/// @file tests/cpu/dynamics/test_qeq.cpp
/// @brief Unit tests of `cpu::md::QEq` (cpu/dynamics/qeq.h): constructor,
///        setter and `build()` checks, the accessors other code reads,
///        and the charges and energy of `launch()` and `run()` against the
///        two-atom closed form, periodic direct sum and shielded water charges.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/units/frame.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"
#include "cpu/potentials/force_determinism_helpers.h"

using namespace ATV;

namespace
{

/// Two-atom diatomic along z at separation r, types 1 and 2, in a large box.
cpu::Frame diatomic(double r)
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 20.0;
        f.span(kAtom_y)[i] = 20.0;
        f.span(kAtom_z)[i] = 20.0 + r * i;
        f.span(kAtom_charge)[i] = 0.0;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(40.0);
    return f;
}

void run_once(cpu::md::QEq& qeq, cpu::Frame& f)
{
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    qeq.build({ctx, f});
    qeq.launch({ctx, f, /*stage=*/0, /*step=*/0});
}

/// 27 atoms of two types on a jittered simple cubic lattice, in a cube or a sheared cell of edge 9.
cpu::Frame crystal(bool sheared)
{
    cpu::Frame f(27);
    Mat3 cell = Mat3::diagonal(9., 9., 9.);
    if (sheared)
    {
        cell(0, 1) = 2.5;
        cell(1, 2) = -1.5;
    }
    f.box = cpu::Box(cell);
    for (int i = 0; i < 27; ++i)
    {
        const int layer = i / 9;
        const double jitter = 0.02 * std::sin(1.7 * i);
        const Vec3 r = f.box.to_cartesian({(i % 3) / 3. + jitter, (i / 3 % 3) / 3. - jitter, layer / 3. + jitter});
        f.span(kAtom_x)[i] = r[0];
        f.span(kAtom_y)[i] = r[1];
        f.span(kAtom_z)[i] = r[2];
        f.span(kAtom_type)[i] = 1 + i % 2;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_charge)[i] = 0;
    }
    return f;
}

/// The charges minimize the objective: χ_i + η_i q_i + Σ_j k q_j / r_ij is the
/// same for all atoms, summed over the nearest image of every other atom.
void expect_equal_electronegativity(const std::function<void(cpu::md::QEq&, cpu::Frame&, double)>& solve)
{
    for (const bool sheared : {false, true})
    {
        // The cell is wider than twice the first cutoff only.
        for (const double cutoff : {3.2, 6., 40.})
        {
            SCOPED_TRACE(testing::Message() << "sheared " << sheared << " cutoff " << cutoff);
            auto f = crystal(sheared);
            const double chi[] = {4., 7.};
            const double eta[] = {60., 75.};
            cpu::md::QEq qeq(cutoff, 0.5);
            qeq.set_type(1, chi[0], eta[0]);
            qeq.set_type(2, chi[1], eta[1]);
            const cpu::Frame geometry = f;
            solve(qeq, f, cutoff);
            const auto& q = qeq.charges();
            std::vector<double> mu(27);
            for (int i = 0; i < 27; ++i)
            {
                mu[i] = chi[i % 2] + eta[i % 2] * q[i];
                for (int j = 0; j < 27; ++j)
                {
                    double d[3];
                    int a = 0;
                    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
                        d[a++] = geometry.span(key)[i] - geometry.span(key)[j];
                    geometry.box.min_image(d[0], d[1], d[2]);
                    const double r = std::hypot(d[0], d[1], d[2]);
                    if (i != j && r <= cutoff)
                        mu[i] += q[j] / r;
                }
                EXPECT_NEAR(mu[i], mu[0], 1e-10) << i;
            }
            EXPECT_NEAR(qeq.net_charge(), 0.5, 1e-12);
        }
    }
}

cpu::Frame water()
{
    constexpr double xyz[][3] = {{16.05, 16.02, 16.11}, {16.03, 16.80, 15.53}, {15.94, 15.28, 15.49}};
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(32.);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i == 0 ? 1 : 2;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
        frame.span(kAtom_charge)[i] = 1.;
    }
    return frame;
}

void expect_shielded_water(const auto& solve)
{
    // LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units metal, periodic 32 Å cube,
    // atom_style charge, pair_style zero 10, neighbor 2 bin. Type parameters below.
    // fix eq all qeq/reaxff 1 0 10 1e-12 params maxiter 500
    // gather_atoms("q", 1, 1) [e] after run 0, then set atom 3 x 16.24 and run 0.
    constexpr double expected[][3] = {{-0.5117842036688979, 0.2557478619985834, 0.2560363416703144},
                                      {-0.5078468714995208, 0.2568583499857721, 0.2509885215137487}};
    auto frame = water();
    cpu::md::QEq model(10.);
    model.set_type(1, 8.5000, 17.9978, 1.0503);
    model.set_type(2, 5.3200, 14.8732, 1.0206);
    for (int step = 0; step < 2; ++step)
    {
        SCOPED_TRACE(step);
        if (step == 1)
            frame.span(kAtom_x)[2] = 16.24;
        solve(model, frame, step);
        ASSERT_EQ(model.charges().size(), 3u);
        double total = 0.;
        for (int i = 0; i < 3; ++i)
        {
            const double q = expected[step][i];
            EXPECT_NEAR(frame.span(kAtom_charge)[i], q, 1.e-8 * std::abs(q)) << i;
            EXPECT_NEAR(model.charges()[i], q, 1.e-8 * std::abs(q)) << i;
            total += frame.span(kAtom_charge)[i];
        }
        EXPECT_LT(std::abs(total), 1.e-12);
    }
}

} // namespace

TEST(QEq, ConstructorRejectsInvalidCutoff)
{
    EXPECT_THROW(cpu::md::QEq(-1.0), std::invalid_argument);
    EXPECT_THROW(cpu::md::QEq{std::numeric_limits<double>::infinity()}, std::invalid_argument);
}

TEST(QEq, SetTypeRejectsInvalidParameters)
{
    cpu::md::QEq qeq(10.0);
    EXPECT_THROW(qeq.set_type(1, 4.0, 0.0), std::invalid_argument);
    EXPECT_THROW(qeq.set_type(1, std::numeric_limits<double>::quiet_NaN(), 1.), std::invalid_argument);
    EXPECT_THROW(qeq.set_type(1, 4., std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(QEq, NameIsQeq)
{
    cpu::md::QEq qeq(10.0);
    EXPECT_EQ(qeq.name(), "qeq");
}

TEST(QEq, UpdatesOwnedChargesIsDeclared)
{
    cpu::md::QEq qeq(10.0);
    EXPECT_TRUE(qeq.updates_owned_charges());
}

TEST(QEq, DefaultBindingsIsPreForceAtMinusFifty)
{
    cpu::md::QEq qeq(10.0);
    auto b = qeq.default_bindings();
    ASSERT_EQ(b.size(), 1u);
    EXPECT_EQ(b[0].phase, ATV::slot_of(ATV::md::Phase::pre_force));
    EXPECT_EQ(b[0].order, -50);
}

TEST(QEq, AsNeighborConsumerReportsCutoff)
{
    cpu::md::QEq qeq(10.0);
    ASSERT_NE(qeq.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(qeq.as_neighbor_consumer()->neighbor_cutoff(), qeq.cutoff());
    EXPECT_EQ(qeq.as_neighbor_consumer()->neighbor_list_mode(), cpu::NeighborListMode::Half);
}

TEST(QEq, BuildRejectsUnregisteredAtomType)
{
    auto f = diatomic(1.5);
    cpu::Context ctx;
    cpu::md::QEq qeq(10.0);
    qeq.set_type(1, 4.0, 12.0); // type 2 present in frame, not registered
    EXPECT_THROW(qeq.build({ctx, f}), std::runtime_error);
    cpu::md::QEq empty(10.0); // no set_type at all
    EXPECT_THROW(empty.build({ctx, f}), std::runtime_error);
}

TEST(QEq, LaunchMatchesTwoAtomClosedFormCharges)
{
    // Minimize χ₁q + χ₂(−q) + ½(η₁+η₂)q² − (1/r)q² with q₁=q, q₂=−q:
    //   q = (χ₂−χ₁)/(η₁+η₂−2/r)  — bare-1/r LAMMPS qeq/point kernel.
    const double chi1 = 4.0;
    const double eta1 = 12.0;
    const double chi2 = 7.0;
    const double eta2 = 14.0;
    const double r = 1.5;
    auto f = diatomic(r);
    cpu::md::QEq qeq(10.0);
    qeq.set_type(1, chi1, eta1);
    qeq.set_type(2, chi2, eta2);
    run_once(qeq, f);
    const double q_expect = (chi2 - chi1) / (eta1 + eta2 - 2.0 / r);
    EXPECT_NEAR(qeq.charges()[0], q_expect, 1e-12);
    EXPECT_NEAR(qeq.charges()[1], -q_expect, 1e-12);
}

TEST(QEq, LaunchWritesChargesToFrame)
{
    auto f = diatomic(1.5);
    cpu::md::QEq qeq(10.0);
    qeq.set_type(1, 4.0, 12.0);
    qeq.set_type(2, 7.0, 14.0);
    run_once(qeq, f);
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[0]), qeq.charges()[0]);
    EXPECT_DOUBLE_EQ(static_cast<double>(f.span(kAtom_charge)[1]), qeq.charges()[1]);
}

TEST(QEq, LaunchHoldsPrescribedNetCharge)
{
    auto f = diatomic(1.5);
    cpu::md::QEq qeq(10.0);
    qeq.set_type(1, 4.0, 12.0);
    qeq.set_type(2, 7.0, 14.0);
    qeq.set_total_charge(-1.0);
    run_once(qeq, f);
    EXPECT_NEAR(qeq.net_charge(), -1.0, 1e-12);
}

TEST(QEq, LaunchDecouplesAtomsBeyondCutoff)
{
    // r > cutoff ⇒ J = 0 ⇒ q_i = (λ − χ_i)/η_i with Σq = 0:
    //   q₁ = (χ₂−χ₁)/(η₁+η₂) on atom 1.
    const double chi1 = 4.0;
    const double eta1 = 12.0;
    const double chi2 = 7.0;
    const double eta2 = 14.0;
    auto f = diatomic(8.0);
    cpu::md::QEq qeq(5.0);
    qeq.set_type(1, chi1, eta1);
    qeq.set_type(2, chi2, eta2);
    run_once(qeq, f);
    const double q_expect = (chi2 - chi1) / (eta1 + eta2);
    EXPECT_NEAR(qeq.charges()[0], q_expect, 1e-12);
}

TEST(QEq, QeqEnergyMatchesTwoAtomClosedForm)
{
    const double chi1 = 4.0;
    const double eta1 = 12.0;
    const double chi2 = 7.0;
    const double eta2 = 14.0;
    const double r = 1.5;
    auto f = diatomic(r);
    cpu::md::QEq qeq(10.0);
    qeq.set_type(1, chi1, eta1);
    qeq.set_type(2, chi2, eta2);
    run_once(qeq, f);
    const double q = (chi2 - chi1) / (eta1 + eta2 - 2.0 / r);
    const double e_expect = chi1 * q - chi2 * q + 0.5 * (eta1 + eta2) * q * q - q * q / r;
    EXPECT_NEAR(qeq.qeq_energy(), e_expect, 1e-12);
}

TEST(QEq, LaunchChargesAgreeAcrossUnitStyles)
{
    auto native = diatomic(1.5);
    units::annotate(native, "electronic");
    const auto e = units::PhysicalUnits::from_style("electronic");
    const double expected = (7. - 4.) / (120. + 140. - 2. * units::coulomb / 1.5);
    const auto pairs = atv_test::all_pairs_half(2);
    for (const auto* style : {"metal", "real", "si", "cgs", "electron", "micro", "nano"})
    {
        SCOPED_TRACE(style);
        const auto run = units::PhysicalUnits::from_style(style);
        auto work = units::convert(native, style);
        cpu::Context context;
        context.units = units::from_style(style);
        context.md.pair_list = &pairs;
        const units::Conversion length(e.length(), run.length());
        const units::Conversion chi(e.energy() / e.charge(), run.energy() / run.charge());
        const units::Conversion hardness(e.energy() / (e.charge() * e.charge()),
                                         run.energy() / (run.charge() * run.charge()));
        cpu::md::QEq qeq(length(10.));
        qeq.set_type(1, chi(4.), hardness(120.));
        qeq.set_type(2, chi(7.), hardness(140.));
        qeq.build({context, work});
        qeq.launch({context, work, 0, 0});
        const auto result = units::convert(work, "electronic");
        EXPECT_NEAR(result.span(kAtom_charge)[0], expected, 1.e-13);
        EXPECT_NEAR(result.span(kAtom_charge)[1], -expected, 1.e-13);
    }
}

TEST(QEq, LaunchTracksChargedMetalDimerAcrossCutoff)
{
    auto f = diatomic(2.);
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    const auto pairs = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &pairs;
    const double k = ctx.units.coulomb_constant();
    cpu::md::QEq qeq(2.);
    qeq.set_type(1, 4 * k, 12 * k);
    qeq.set_type(2, 7 * k, 14 * k);
    qeq.set_total_charge(0.25);
    qeq.build({ctx, f});
    for (double r : {2., 3., 1.5})
    {
        f.span(kAtom_z)[1] = 20 + r;
        qeq.launch({ctx, f, 0, 0});
        const double j = r <= 2 ? k / r : 0;
        const double a = (3 * k + (14 * k - j) * qeq.qtot()) / (26 * k - 2 * j);
        const double b = qeq.qtot() - a;
        EXPECT_NEAR(f.span(kAtom_charge)[0], a, 1e-12);
        EXPECT_NEAR(f.span(kAtom_charge)[1], b, 1e-12);
        EXPECT_NEAR(qeq.qeq_energy(), k * (4 * a + 7 * b + 6 * a * a + 7 * b * b) + j * a * b, 1e-12);
    }
}

TEST(QEq, LaunchRejectsInvalidGeometryAndIndefiniteHardness)
{
    auto f = diatomic(0.);
    cpu::md::QEq qeq(2.);
    qeq.set_type(1, 4., 1.);
    qeq.set_type(2, 7., 1.);
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &pairs;
    qeq.build({ctx, f});
    for (double z : {20., 20.5, std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_z)[1] = z;
        EXPECT_THROW(qeq.launch({ctx, f, 0, 0}), std::runtime_error);
    }
}

TEST(QEq, SetTotalChargeRejectsNonfiniteTarget)
{
    cpu::md::QEq qeq(2., 0.5);
    EXPECT_THROW(qeq.set_total_charge(std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(cpu::md::QEq(2., std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_EQ(qeq.qtot(), 0.5);
}

TEST(QEq, LaunchRefreshesHalfListWeightsAcrossPeriodicAndOpenCutoffs)
{
    for (bool periodic : {false, true})
    {
        auto f = diatomic(2);
        if (periodic)
        {
            f.grow(3);
            f.set_nghost(1);
            f.copy_row(2, 1);
            f.rebuild_tag_index(0, 2);
            f.span(kAtom_z)[0] = 39;
        }
        else
        {
            f.box = cpu::Box{};
        }
        cpu::PairList list;
        list.cutoff = 2;
        list.inum = 2;
        list.ilist = {0, 1};
        list.numneigh = {1, 0};
        list.firstneigh = {0, 1};
        list.neighbors = {periodic ? 2 : 1};
        list.total_pairs = 1;
        const int owner[] = {0, 1, 1};
        cpu::Context ctx;
        ctx.md.pair_list = &list;
        ctx.md.image_owner = owner;
        ctx.md.image_owner_rows = f.n_total();
        cpu::md::QEq sparse(2);
        cpu::md::QEq single(2);
        for (auto* solver : {&sparse, &single})
        {
            solver->set_total_charge(.25);
            solver->set_type(1, 3, 12);
            solver->set_type(2, 6, 14);
        }
        sparse.build({ctx, f});
        for (double distance : {1.9, 2., 2.1})
        {
            f.span(kAtom_z)[1] = periodic ? distance - 1 : 20 + distance;
            if (periodic)
                f.span(kAtom_z)[2] = 39 + distance;
            single.run(f, "lj");
            sparse.launch({ctx, f, 0, 0});
            for (int i = 0; i < 2; ++i)
                EXPECT_NEAR(sparse.charges()[i], single.charges()[i], 1e-12);
            EXPECT_NEAR(sparse.qeq_energy(), single.qeq_energy(), 1e-12);
        }
    }
}

TEST(QEq, LaunchRejectsMissingOrShortList)
{
    auto f = diatomic(1.5);
    cpu::md::QEq qeq(10.0);
    qeq.set_type(1, 4.0, 12.0);
    qeq.set_type(2, 7.0, 14.0);
    cpu::Context ctx;
    qeq.build({ctx, f});
    EXPECT_THROW(qeq.launch({ctx, f, 0, 0}), std::runtime_error);
    auto pairs = atv_test::all_pairs_half(2);
    pairs.cutoff = 9.9;
    ctx.md.pair_list = &pairs;
    EXPECT_THROW(qeq.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(QEq, LaunchEqualizesElectronegativityOverNearestImages)
{
    expect_equal_electronegativity([](cpu::md::QEq& qeq, cpu::Frame& f, double cutoff) {
        ATV::test::ListedFrame fixture(f, cutoff);
        qeq.build({fixture.context, f});
        qeq.launch({fixture.context, f, 0, 0});
    });
}

TEST(QEq, RunEqualizesElectronegativityOverNearestImages)
{
    expect_equal_electronegativity([](cpu::md::QEq& qeq, cpu::Frame& f, double) { qeq.run(f, "lj"); });
}

TEST(QEq, RunRecomputesChargedObjectiveAcrossCutoff)
{
    auto frame = diatomic(2.);
    cpu::md::QEq model(2., 0.25);
    model.set_type(1, 4., 12.);
    model.set_type(2, 7., 14.);
    model.run(frame, "lj");
    EXPECT_NEAR(frame.span(kAtom_charge)[0], 0.255, 1.e-12);
    EXPECT_NEAR(model.charges()[1], -0.005, 1.e-12);
    EXPECT_NEAR(model.qeq_energy(), 4399. / 3200., 1.e-12);
    frame.span(kAtom_z)[1] += 1.;
    model.run(frame, "lj");
    EXPECT_NEAR(model.net_charge(), 0.25, 1.e-12);
    EXPECT_NEAR(model.charges()[1], 0., 1.e-12);
    EXPECT_NEAR(model.qeq_energy(), 11. / 8., 1.e-12);
}

TEST(QEq, RunRejectsInvalidInputs)
{
    auto frame = diatomic(2.);
    cpu::md::QEq model(2., 0.25);
    model.set_type(1, 4., 12.);
    EXPECT_THROW(model.run(frame, "lj"), std::runtime_error);
    model.set_type(2, 7., 14.);
    frame.span(kAtom_z)[1] = frame.span(kAtom_z)[0];
    EXPECT_THROW(model.run(frame, "lj"), std::runtime_error);
    cpu::Frame empty(0);
    EXPECT_THROW(model.run(empty, "lj"), std::invalid_argument);
}

TEST(QEq, RunCountsBothCutoffNeighborsOnPeriodicChain)
{
    constexpr int n = 32;
    cpu::Frame frame(n);
    frame.box = cpu::Box::orthorhombic(n, 2., 2.);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_type)[i] = 1 + i % 2;
        frame.span(kAtom_x)[i] = i - 5;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0.;
    }
    cpu::md::QEq model(1.);
    model.set_type(1, 4., 12.);
    model.set_type(2, 7., 14.);
    model.run(frame, "lj");
    // Each site couples to two neighbors of opposite charge at unit distance.
    const double q = (7. - 4.) / (12. + 14. - 4.);
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(model.charges()[i], i % 2 ? -q : q, 1e-12);
    EXPECT_NEAR(model.qeq_energy(), -3. * n * q / 4., 1e-12);

    // A uniform RHS alone cannot reveal the unstable alternating mode.
    model.set_type(1, 4., 1.);
    model.set_type(2, 4., 1.);
    EXPECT_THROW(model.run(frame, "lj"), std::runtime_error);
}

TEST(QEq, PcgIterationsCountsActiveRightHandSidesAndResetsForDirectSolve)
{
    cpu::Frame chain(32);
    chain.box = cpu::Box::orthorhombic(32., 2., 2.);
    for (int i = 0; i < chain.nlocal(); ++i)
    {
        chain.span(kAtom_type)[i] = 1;
        chain.span(kAtom_x)[i] = i;
        chain.span(kAtom_y)[i] = chain.span(kAtom_z)[i] = 0.;
    }
    cpu::md::QEq model(1.);
    model.set_type(1, 0., 12.);
    model.set_type(2, 3., 14.);
    model.run(chain, "lj");
    // Zero first RHS, constant second RHS is an eigenvector.
    EXPECT_EQ(model.pcg_iterations(), (std::array<int, 2>{0, 1}));
    auto pair = diatomic(2.);
    model.run(pair, "lj");
    EXPECT_EQ(model.pcg_iterations(), (std::array<int, 2>{0, 0}));
}

TEST(QEq, SetTypeRejectsMixedOrInvalidShielding)
{
    cpu::md::QEq model(10);
    for (double gamma : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(model.set_type(1, 4, 12, gamma), std::invalid_argument);
    model.set_type(1, 4, 12, 1.);
    EXPECT_THROW(model.set_type(2, 7, 14), std::invalid_argument);
    EXPECT_THROW(model.set_total_charge(1), std::invalid_argument);
    cpu::md::QEq point(10, 1);
    EXPECT_THROW(point.set_type(1, 4, 12, 1.), std::invalid_argument);
    point.set_type(1, 4, 12);
    EXPECT_THROW(point.set_type(2, 7, 14, 1.), std::invalid_argument);
}

TEST(QEq, RunShieldedPairUsesFullHardnessAndTaper)
{
    // Neutral dimer: dE(q,-q)/dq = chi1-chi2 + (eta1+eta2-2H12)q.
    // At half range the taper is 1/2. The mixed shielding volume is 1 Å³.
    cpu::md::QEq model(4.);
    model.set_type(1, 4, 17, 2.);
    model.set_type(2, 7, 14, .5);
    for (double r : {2., 4., 5., 38.})
    {
        auto f = diatomic(r);
        model.run(f, "metal");
        const double w = r == 2. || r == 38. ? 7.2 / std::cbrt(9.) : 0.;
        const double q = 3 / (31 - 2 * w);
        EXPECT_NEAR(f.span(kAtom_charge)[0], q, 1.e-12);
        EXPECT_NEAR(f.span(kAtom_charge)[1], -q, 1.e-12);
        EXPECT_NEAR(model.qeq_energy(), -1.5 * q, 1.e-12);
        EXPECT_GT(model.pcg_iterations()[0], 0);
    }
}

TEST(QEq, RunShieldedWaterTracksHydrogenDisplacement)
{
    expect_shielded_water([](cpu::md::QEq& model, cpu::Frame& frame, int) { model.run(frame, "metal"); });
}

TEST(QEq, RunShieldedIdenticalTypesAreNeutral)
{
    auto frame = water();
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kAtom_type)[i] = 2;
    cpu::md::QEq model(10.);
    model.set_type(2, 5.3200, 14.8732, 1.0206);
    model.run(frame, "metal");
    // Equal chi makes q = 0 stationary under the neutrality constraint.
    for (int i = 0; i < frame.nlocal(); ++i)
        EXPECT_NEAR(frame.span(kAtom_charge)[i], 0., 1.e-12);
}

TEST(QEq, LaunchShieldedWaterTracksHydrogenDisplacement)
{
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    const auto pairs = atv_test::all_pairs_half(3);
    ctx.md.pair_list = &pairs;
    expect_shielded_water([&](cpu::md::QEq& model, cpu::Frame& frame, int step) {
        if (step == 0)
            model.build({ctx, frame});
        model.launch({ctx, frame, 0, step});
    });
}

TEST(QEq, LaunchShieldedPairRequiresPhysicalUnitsAndCoveringList)
{
    auto f = diatomic(1.5);
    cpu::Context ctx;
    cpu::md::QEq model(10.);
    model.set_type(1, 0, 17, 1.);
    model.set_type(2, 0, 14, 1.);
    EXPECT_THROW(model.build({ctx, f}), std::invalid_argument);
    ctx.units = units::from_style("metal");
    model.build({ctx, f});
    EXPECT_THROW(model.launch({ctx, f, 0, 0}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &list;
    model.launch({ctx, f, 0, 0});
    EXPECT_EQ(model.pcg_iterations()[0], 0);
    EXPECT_EQ(model.charges()[0], 0.);
    EXPECT_EQ(model.charges()[1], 0.);
}

TEST(QEq, RunShieldedBreakdownPreservesFrameCharges)
{
    auto f = diatomic(1.);
    f.span(kAtom_charge)[1] = 0.5;
    cpu::md::QEq model(10.);
    model.set_type(1, 1, 1, 1.);
    model.set_type(2, -1, 1, 1.);
    // Opposite electronegativities excite the negative eigenvalue eta-H12.
    EXPECT_THROW(model.run(f, "metal"), std::runtime_error);
    EXPECT_EQ(f.span(kAtom_charge)[1], 0.5);
}
