#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;
using cpu::minimizer::InternalCoordinates;

TEST(InternalCoordinates, ConstructorRejectsInvalidMetric) {
    EXPECT_THROW(InternalCoordinates(0), std::invalid_argument);
    EXPECT_THROW(InternalCoordinates(1, NAN), std::invalid_argument);
}

TEST(InternalCoordinates, LaunchRejectsNonfiniteForces) {
    InternalCoordinates opt;
    atv_test::minimize::expect_nonfinite_force_rejected(opt);
}

TEST(InternalCoordinates, LaunchRestoresFixedReactionsAfterRejectedTrials) {
    atv_test::minimize::expect_fixed_rollback<InternalCoordinates>();
}

TEST(InternalCoordinates, LaunchStopsAfterFailedSearch) {
    InternalCoordinates opt;
    atv_test::minimize::expect_failed_line_search_stops_at_origin(
        opt, "internal_line_search_failed");
}

TEST(InternalCoordinates, LaunchReportsMobileMetrics) {
    atv_test::minimize::expect_projected_step<InternalCoordinates>();
}

TEST(InternalCoordinates, LaunchRetainsTranslationOutsideBondSpace) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_tag)[0] = 9;
    f.span(kAtom_tag)[1] = 3;
    f.rebuild_tag_index(0, 2);
    f.add_bond(9, 3, 0);
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 1;
    cpu::Context ctx;
    InternalCoordinates opt;
    opt.build({ctx, f});
    for (auto p :
         {minimizer::Phase::search_direction, minimizer::Phase::line_search})
        opt.launch({ctx, f, slot_of(p), 0});
    EXPECT_NEAR(f.span(kAtom_x)[0], 0.01, 1e-8);
    EXPECT_NEAR(f.span(kAtom_x)[1], 1.01, 1e-7);
}

TEST(InternalCoordinates, BuildRejectsMultipleRanks) {
    cpu::Context ctx;
    ctx.mpi_size = 2;
    cpu::Frame f(1);
    InternalCoordinates opt;
    EXPECT_THROW(opt.build({ctx, f}), std::invalid_argument);
}

TEST(InternalCoordinates,
     LaunchRestoresImagesAndEnergySharesOnReplayException) {
    cpu::Frame f(1);
    f.span(kAtom_fx)[0] = 2;
    f.span(kAtom_image)(0, 1) = 4;
    f.meta.get(kEnergyBond) = 5;
    f.meta.get(kStress)[3] = 6;
    cpu::Context ctx;
    ctx.opt.reeval_forces = [&](bool) {
        f.span(kAtom_image)(0, 1) = 5;
        f.meta.get(kEnergyBond) = 2;
        f.meta.get(kStress)[3] = 0;
        throw std::runtime_error("trial rejected");
    };
    InternalCoordinates opt;
    opt.build({ctx, f});
    opt.launch({ctx, f, slot_of(minimizer::Phase::search_direction), 0});
    EXPECT_THROW(
        opt.launch({ctx, f, slot_of(minimizer::Phase::line_search), 0}),
        std::runtime_error);
    EXPECT_EQ(f.span(kAtom_image)(0, 1), 4);
    EXPECT_EQ(f.meta.get(kEnergyBond), 5);
    EXPECT_EQ(f.meta.get(kStress)[3], 6);
    EXPECT_FALSE(ctx.opt.line_search_trial);
    EXPECT_FALSE(ctx.exec.trial_evaluation);
}

TEST(InternalCoordinates, LaunchMeasuresDisplacementAcrossPeriodicBoundary) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_x)[0] = 9.99;
    f.span(kAtom_fx)[0] = 2;
    cpu::Context ctx;
    ConvergenceMetrics metrics;
    ctx.loop.metrics = &metrics;
    ctx.opt.reeval_forces = [&](bool) {
        f.span(kAtom_x)[0] -= 10;
        f.span(kAtom_image)(0, 0)++;
        f.meta.get(kEnergy) = -1;
    };
    InternalCoordinates opt;
    opt.build({ctx, f});
    for (auto p :
         {minimizer::Phase::search_direction, minimizer::Phase::line_search,
          minimizer::Phase::convergence_check})
        opt.launch({ctx, f, slot_of(p), 0});
    EXPECT_NEAR(metrics.max_displacement, 0.02, 1e-6);
}
