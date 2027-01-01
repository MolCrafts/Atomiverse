#include "atomiverse/cpu/observe/resp_charges.h"
#include "esp_charges_helpers.h"
#include <limits>

using namespace ATV;
using namespace atv_test::esp;
using ATV::cpu::RESPCharges;

TEST(RESPCharges, ConstructorRejectsInvalidWeights)
{
    EXPECT_THROW(RESPCharges{-1.}, std::invalid_argument);
    EXPECT_THROW(RESPCharges{std::numeric_limits<double>::infinity()}, std::invalid_argument);
}

TEST(RESPCharges, FitPotentialSolvesHyperbolicStationarityWithHydrogenExemption)
{
    cpu::Frame frame(2);
    units::annotate(frame, "electron");
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 1.;
    // At x=-1 bohr the model is q/2 for charges (q,-q).
    // Set V so the derivative at q=0.2 vanishes for each restraint count.
    for (bool exempt : {true, false})
    {
        const double v = .1 + 2 * .0005 * (exempt ? 1 : 2) * .2 / std::sqrt(.05);
        auto q = RESPCharges{.0005, exempt}.fit_potential({v * units::kHartreeInEv}, {{-1, 0, 0}}, frame, 0.);
        EXPECT_NEAR(q[0], .2, 1e-7);
        EXPECT_NEAR(q[1], -.2, 1e-7);
    }
}

TEST(RESPCharges, FitPotentialPreservesIonChargeAcrossFrameUnits)
{
    auto f = h2o_frame();
    units::annotate(f, "electronic");
    const auto native = units::PhysicalUnits::from_style("electronic");
    const auto si = units::PhysicalUnits::from_style("si");
    const units::Conversion charge(native.charge(), si.charge());
    const auto grid = cpu::MKCharges{}.grid(f);
    const auto v = point_charge_potential(f, {.2, .4, .4}, grid);
    const auto electron = units::PhysicalUnits::from_style("electron");
    const auto potential = electron.energy() / electron.charge();
    auto q = RESPCharges{}.fit_potential(v, grid, f, 1., potential);
    auto other = RESPCharges{}.fit_potential(v, grid, units::convert(f, "si"), charge(1.), potential, native.length());
    EXPECT_NEAR(q[0] + q[1] + q[2], 1., 1e-10);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(charge.inverse(other[i]), q[i], 1e-10);
}

TEST(RESPCharges, FitPotentialWithoutRestraintMatchesMkAndNeedsADeterminingGrid)
{
    auto f = h2o_frame();
    const auto grid = cpu::MKCharges{}.grid(f);
    const auto v = point_charge_potential(f, kTrueQ, grid);
    EXPECT_EQ(RESPCharges{0.}.fit_potential(v, grid, f, 0.), cpu::MKCharges{}.fit_potential(v, grid, f, 0.));
    cpu::Frame h(2);
    h.span(kAtom_atomic_number)[0] = h.span(kAtom_atomic_number)[1] = 1;
    // Two hydrogens at one place: only the sum of their charges is determined.
    EXPECT_THROW((void)RESPCharges{}.fit_potential({.1}, {{2, 0, 0}}, h, 1.), std::runtime_error);
}

TEST(RESPCharges, FitPotentialRejectsInvalidInputs)
{
    auto f = h2o_frame();
    const RESPCharges fit;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::array<double, 3>> grid = {{0, 0, 0}};
    EXPECT_THROW((void)fit.fit_potential({}, grid, f, 0.), std::invalid_argument);
    EXPECT_THROW((void)fit.fit_potential({}, {}, f, 0.), std::invalid_argument);
    EXPECT_THROW((void)fit.fit_potential({nan}, grid, f, 0.), std::invalid_argument);
    EXPECT_THROW((void)fit.fit_potential({1}, grid, f, nan), std::invalid_argument);
    EXPECT_THROW((void)fit.fit_potential({1}, {{0, 0, nan}}, f, 0.), std::invalid_argument);
    EXPECT_THROW((void)fit.fit_potential({1}, grid, cpu::Frame(0), 0.), std::invalid_argument);
    f.span(kAtom_z)[0] = 0;
    EXPECT_THROW((void)RESPCharges{0.}.fit_potential({1}, grid, f, 0.), std::invalid_argument);
    // A coincident site within a full SIMD batch invalidates the whole fit.
    cpu::Frame chain(16);
    for (int i = 0; i < chain.nlocal(); ++i)
    {
        chain.span(kAtom_atomic_number)[i] = 6;
        chain.span(kAtom_x)[i] = i;
    }
    EXPECT_THROW((void)fit.fit_potential({1}, {{3, 0, 0}}, chain, 0.), std::invalid_argument);

    f.span(kAtom_atomic_number)[0] = 0;
    EXPECT_THROW((void)fit.fit_potential({1}, {{1, 0, 0}}, f, 0.), std::invalid_argument);
}

TEST(RESPCharges, FitPotentialReportsSingularExemptSites)
{
    // Three distinct hydrogens need two independent probes in addition
    // to the total charge. Repeating the same probe adds no information.
    cpu::Frame ammonia(4);
    ammonia.span(kAtom_atomic_number)[0] = 7;
    for (int i = 1; i < 4; ++i)
        ammonia.span(kAtom_atomic_number)[i] = 1;
    ammonia.span(kAtom_x)[1] = ammonia.span(kAtom_y)[2] = ammonia.span(kAtom_z)[3] = 1.;
    const std::array<double, 3> probe{2., 3., 4.};
    EXPECT_THROW((void)RESPCharges{}.fit_potential({0.}, {probe}, ammonia, 0.), std::runtime_error);
    EXPECT_THROW((void)RESPCharges{}.fit_potential({0., 0.}, {probe, probe}, ammonia, 0.), std::runtime_error);

    auto f = h2o_frame();
    f.span(kAtom_y)[2] = f.span(kAtom_y)[1];
    EXPECT_THROW((void)RESPCharges{}.fit_potential({0.}, {{3, 0, 0}}, f, 0.), std::runtime_error);
}

TEST(RESPCharges, FitPotentialReportsIterationLimit)
{
    cpu::Frame frame(2);
    units::annotate(frame, "electron");
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 1.;
    // Near the linear tail of the restraint, d*V = qwt for
    // d = 1/14 - 1/15. Fixed point updates converge too slowly.
    EXPECT_THROW((void)RESPCharges{}.fit_potential({.0005 * 210 * units::kHartreeInEv}, {{-14, 0, 0}}, frame, 0.),
                 std::runtime_error);
}

namespace
{
void insert_maps(cpu::Frame& frame)
{
    auto& block = frame.blocks.try_emplace("resp", frame.nlocal()).first->second;
    for (auto key : {RESPCharges::group_1, RESPCharges::frozen_1, RESPCharges::group_2, RESPCharges::frozen_2})
        block.insert(key.key, {.dtype = key.dtype});
}
} // namespace

TEST(RESPCharges, FitTwoStageWeightsTiedSitesByMultiplicity)
{
    // Two coincident H sites share q. The third has -2q. At x=-1 bohr
    // the predicted potential is q. Choose V by setting dE/dq=0 at .2 e.
    cpu::Frame frame(3);
    units::annotate(frame, "electron");
    insert_maps(frame);
    for (int i = 0; i < 3; ++i)
        frame.span(kAtom_atomic_number)[i] = 1;
    frame.span(kAtom_x)[2] = 1.;
    for (auto key : {RESPCharges::group_1, RESPCharges::group_2})
        frame.span(key)[0] = frame.span(key)[1] = 71;
    for (bool exempt : {true, false})
    {
        const double v = .2 + (exempt ? 0. : .0005 * (.4 / std::sqrt(.05) + .8 / std::sqrt(.17)));
        const auto [one, two] =
            RESPCharges{.0005, exempt}.fit_two_stage({v * units::kHartreeInEv}, {{-1., 0., 0.}}, frame, 0., .0005);
        for (const auto* stage : {&one, &two})
        {
            EXPECT_NEAR((*stage)[0], .2, 1e-7);
            EXPECT_EQ((*stage)[0], (*stage)[1]);
            EXPECT_NEAR((*stage)[2], -.4, 2e-7);
            EXPECT_NEAR(2 * (*stage)[0] + (*stage)[2], 0., 1e-10);
        }
    }
    // The same probe cannot distinguish the two sites once the tie is removed.
    frame.span(RESPCharges::group_2)[0] = 0;
    EXPECT_THROW((void)RESPCharges{}.fit_two_stage({0.}, {{-1., 0., 0.}}, frame, 0.), std::runtime_error);
}

TEST(RESPCharges, FitTwoStageFreezesOnlySuppliedChargesAndRoundsInElementaryUnits)
{
    auto f = h2o_frame();
    units::annotate(f, "electronic");
    insert_maps(f);
    const auto grid = cpu::MKCharges{}.grid(f);
    const auto v = point_charge_potential(f, kTrueQ, grid);
    const auto native = units::PhysicalUnits::from_style("electronic");
    const auto electron = units::PhysicalUnits::from_style("electron");
    const auto potential = electron.energy() / electron.charge();
    const RESPCharges fit;
    for (int i = 0; i < 3; ++i)
        f.span(RESPCharges::frozen_1)[i] = 1;
    f.block("atoms").mark_unset("charge");
    EXPECT_THROW((void)fit.fit_two_stage(v, grid, f, 0., .001, potential), std::invalid_argument);
    // Exact binary fractions round to a nonzero residual in the second
    // stage. Only the free hydrogen may absorb it.
    f.span(kAtom_charge)[0] = -.390625;
    f.span(kAtom_charge)[1] = f.span(kAtom_charge)[2] = .1953125;
    f.span(RESPCharges::frozen_2)[0] = f.span(RESPCharges::frozen_2)[1] = 1;
    const auto [one, two] = fit.fit_two_stage(v, grid, f, 0., .001, potential);
    EXPECT_DOUBLE_EQ(one[1], .1953125);
    EXPECT_DOUBLE_EQ(two[1], .195312);
    EXPECT_NEAR(two[2], .195313, 1e-10);
    const auto si = units::PhysicalUnits::from_style("si");
    const units::Conversion charge(native.charge(), si.charge());
    // Use exactly representable decimal seeds away from a rounding midpoint
    // for the conversion through SI.
    f.span(kAtom_charge)[0] = -.5;
    f.span(kAtom_charge)[1] = f.span(kAtom_charge)[2] = .25;
    f.span(RESPCharges::frozen_2)[2] = 1;
    const auto result = fit.fit_two_stage(v, grid, units::convert(f, "si"), 0., .001, potential, native.length());
    EXPECT_NEAR(charge.inverse(result.second[1]), .25, 1e-10);
    EXPECT_THROW((void)fit.fit_two_stage(v, grid, f, 1., .001, potential), std::invalid_argument);
}

TEST(RESPCharges, FitTwoStageRejectsConflictingGroups)
{
    auto frame = h2o_frame();
    insert_maps(frame);
    const auto grid = cpu::MKCharges{}.grid(frame);
    const auto values = point_charge_potential(frame, kTrueQ, grid);
    auto fit = [&] { return RESPCharges{}.fit_two_stage(values, grid, frame, 0.); };
    frame.span(kAtom_charge)[0] = -.5;
    frame.span(kAtom_charge)[1] = .25;
    frame.span(RESPCharges::group_1)[0] = frame.span(RESPCharges::group_1)[1] = 5;
    frame.span(RESPCharges::frozen_1)[0] = 1;
    EXPECT_THROW(fit(), std::invalid_argument);
    frame.span(RESPCharges::frozen_1)[1] = 1;
    EXPECT_THROW(fit(), std::invalid_argument);
    frame.span(RESPCharges::group_1)[1] = 0;
    frame.block("resp").restride("group_2", 2);
    EXPECT_THROW(fit(), std::invalid_argument);
}
