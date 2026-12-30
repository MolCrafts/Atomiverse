/// @file tests/cpu/multiscale/test_qmmm_oniom.cpp
/// @brief Unit tests of `cpu::QmmmOniom` (cpu/multiscale/qmmm_oniom.h):
///        two-layer subtractive ONIOM energy identity and forces.
#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/column.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/units/frame.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"

using namespace ATV;

TEST(QmmmOniom, LaunchAddsHighPlusLowRealMinusLowModelEnergy)
{
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = 0.74;
    f.span(kAtom_x)[2] = 5.0;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_atomic_number)[2] = 18;
    f.span(kAtom_type)[2] = 18;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_tag)[2] = 3;
    for (int i = 0; i < 3; ++i)
        f.span(kAtom_charge)[i] = 0;
    f.box = cpu::Box::cubic(30);
    f.blocks.at("atoms").insert("qm",
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    f.span(cpu::kAtomQm)[0] = 1;
    f.span(cpu::kAtomQm)[1] = 1;
    f.span(cpu::kAtomQm)[2] = 0;
    f.meta.get(kEnergy) = 0;
    f.meta.get(kEnergyElectronic) = 0;

    // H–H and Ar–Ar diagonals so E_low(model) and E_low(real) both nonzero.
    const double eps = 0.01;
    const double sigma = 3.4;
    const double cut = 12.0;
    cpu::QmmmOniom oniom{{{1, 1, eps, sigma}, {18, 18, eps, sigma}}, cut};
    cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch};

    oniom.set_evaluator(std::move(dftb));

    ATV::test::ListedFrame fixture(f, 12.0);
    auto& ctx = fixture.context;
    oniom.build({ctx, f});
    cpu::LaunchContext lc{ctx, f, 0, 0};
    lc.forces_requested = false;
    oniom.launch(lc);

    const double E = f.meta.get(kEnergy);
    const double recon = oniom.last_high_energy() + oniom.last_low_real_energy() - oniom.last_low_model_energy();
    EXPECT_TRUE(std::isfinite(E));
    // Associativity of kEnergy += high; += (real−model) vs high+real−model.
    EXPECT_NEAR(E, recon, 1e-9);
    EXPECT_NE(oniom.last_low_model_energy(), 0.0); // H–H low present
    // Real includes H–Ar (and Ar–Ar if any); must differ from model-only.
    EXPECT_GT(std::fabs(oniom.last_low_real_energy() - oniom.last_low_model_energy()), 1e-6);
}

TEST(QmmmOniom, LaunchWritesFiniteForcesWhenRequested)
{
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = 0.74;
    f.span(kAtom_x)[2] = 4.0;
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 1;
    f.span(kAtom_atomic_number)[2] = 18;
    f.span(kAtom_type)[2] = 18;
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_charge)[i] = 0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(30);
    f.blocks.at("atoms").insert("qm",
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    f.span(cpu::kAtomQm)[0] = 1;
    f.span(cpu::kAtomQm)[1] = 1;
    f.span(cpu::kAtomQm)[2] = 0;
    f.meta.get(kEnergy) = 0;

    cpu::QmmmOniom oniom{{{1, 1, 0.01, 3.4}, {18, 18, 0.01, 3.4}}, 12.0};
    cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch};

    oniom.set_evaluator(std::move(dftb));
    ATV::test::ListedFrame fixture(f, 12.0);
    auto& ctx = fixture.context;
    oniom.build({ctx, f});
    cpu::LaunchContext lc{ctx, f, 0, 0};
    lc.forces_requested = true;
    oniom.launch(lc);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_TRUE(std::isfinite(f.span(kAtom_fx)[i]));
        EXPECT_TRUE(std::isfinite(f.span(kAtom_fy)[i]));
        EXPECT_TRUE(std::isfinite(f.span(kAtom_fz)[i]));
    }
}

TEST(QmmmOniom, LaunchCancelsIdenticalModelEnergyAndForces)
{
    using cpu::multiscale::internal::ClassicalNonbonded;
    struct MatchedEngine : cpu::QmEvaluator
    {
        ClassicalNonbonded low{{{1, 1, 0.02, 1.0}}, 6};
        std::string qm_evaluator_name() const override { return "matched"; }
        void prepare(const cpu::BuildContext& ctx) override
        {
            EXPECT_EQ(units::frame_profile(ctx.frame), "electronic");
            ctx.frame.block("atoms").insert(
                kAtom_type.key, cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kAtom_type.wire_id});
            ctx.frame.span(kAtom_type)[0] = ctx.frame.span(kAtom_type)[1] = 1;
        }
        void evaluate(const cpu::LaunchContext& ctx) override
        {
            ATV::test::ListedFrame fixture(ctx.frame, 6);
            ctx.frame.meta.get(kEnergy) = low.launch({fixture.context, ctx.frame, 0, 0}, {}, ctx.forces_requested).real;
            EXPECT_NE(ctx.frame.span(kAtom_fx)[0], 0);
        }
    };
    cpu::Frame f(3);
    units::annotate(f, "electronic");
    f.block("atoms").insert("qm", cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = f.span(kAtom_type)[i] = 1;
        f.span(cpu::kAtomQm)[i] = static_cast<int>(i != 1);
    }
    f.span(kAtom_x)[1] = 2.8;
    f.span(kAtom_x)[2] = 1.3;
    ClassicalNonbonded low{{{1, 1, 0.02, 1.0}}, 6};
    ATV::test::ListedFrame fixture(f, 6);
    auto& ctx = fixture.context;
    const double expected = low.launch({ctx, f, 0, 0}, {}, true).real;
    double forces[3];
    for (int i = 0; i < 3; ++i)
    {
        forces[i] = f.span(kAtom_fx)[i];
        f.span(kAtom_fx)[i] = 0;
    }
    cpu::QmmmOniom coupling{{{1, 1, 0.02, 1.0}}, 6};
    coupling.set_evaluator(MatchedEngine{});
    coupling.build({ctx, f});
    coupling.launch({ctx, f, 0, 0, true});
    EXPECT_NE(coupling.last_low_model_energy(), 0);
    EXPECT_NEAR(f.meta.get(kEnergy), expected, 1e-12);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(f.span(kAtom_fx)[i], forces[i], 1e-12);
}

TEST(QmmmOniom, LaunchProjectsBothBoundariesWithSignedAccumulation)
{
    struct Layer : cpu::QmEvaluator
    {
        explicit Layer(double constant) : value(constant) {}
        double value;
        int prepared = 0;
        [[nodiscard]] std::string qm_evaluator_name() const override { return "constant"; }
        void prepare(const cpu::BuildContext& ctx) override { prepared = ctx.frame.nlocal(); }
        void evaluate(const cpu::LaunchContext& ctx) override
        {
            ctx.frame.meta.get(kEnergy) = value;
            if (ctx.forces_requested)
            {
                for (int j = 0; j < prepared; ++j)
                    ctx.frame.span(kAtom_fx)[j] = value;
            }
        }
    } high(5), model(2), intermediate(7);
    cpu::Frame f(3);
    for (auto key : {cpu::kAtomQm, cpu::kAtomQmIntermediate})
    {
        f.block("atoms").insert(key.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    }
    for (int j = 0; j < 3; ++j)
    {
        f.span(kAtom_tag)[j] = j + 1;
        f.span(kAtom_x)[j] = j;
        f.span(kAtom_fx)[j] = 1;
        f.span(kAtom_atomic_number)[j] = f.span(kAtom_type)[j] = 1;
        f.span(cpu::kAtomQm)[j] = static_cast<int>(j == 0);
        f.span(cpu::kAtomQmIntermediate)[j] = static_cast<int>(j < 2);
    }
    f.rebuild_tag_index(0, 3);
    f.add_bond(1, 2, 1);
    f.add_bond(2, 3, 1);
    ATV::test::ListedFrame fixture(f, 6);
    auto& ctx = fixture.context;
    cpu::QmmmOniom term{{{1, 1, 0, 1}}, 6};
    term.set_link_scale(.25);
    term.set_evaluator_ref(high);
    term.set_middle_evaluators_ref(intermediate, model);
    f.span(cpu::kAtomQmIntermediate)[0] = 0;
    EXPECT_THROW(term.build({ctx, f}), std::invalid_argument);
    EXPECT_EQ(high.prepared + model.prepared + intermediate.prepared, 0);
    f.span(cpu::kAtomQmIntermediate)[0] = 1;
    term.build({ctx, f});
    EXPECT_EQ(high.prepared, 2);
    EXPECT_EQ(model.prepared, 2);
    EXPECT_EQ(intermediate.prepared, 3);
    EXPECT_EQ(term.last_n_links(), 1);
    EXPECT_EQ(term.last_n_intermediate_links(), 1);
    f.meta.get(kEnergy) = 9;
    f.meta.get(kEnergyElectronic) = 4;
    term.launch({ctx, f, 0, 0, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 19);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyElectronic), 14);
    EXPECT_DOUBLE_EQ(term.last_middle_model_energy(), 2);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 13.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 14);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 2.75);
    term.launch({ctx, f, 0, 1, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 29);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 14);
}

TEST(QmmmOniom, AsNeighborConsumerRequestsHalfList)
{
    const cpu::QmmmOniom oniom{{{1, 1, 0.01, 3.4}}, 6};
    ASSERT_NE(oniom.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(oniom.neighbor_cutoff(), 6);
    EXPECT_EQ(oniom.neighbor_list_mode(), cpu::NeighborListMode::Half);
}

TEST(QmmmOniom, LaunchReconstructsBothCappedLayersForEnergyOnly)
{
    // Chain at x = 1, 0, -1, -2. Change the inner host across a face
    // between preparation and evaluation, within the skin of the list.
    struct Probe : cpu::QmEvaluator
    {
        explicit Probe(int count) : real(count) {}
        int real;
        [[nodiscard]] std::string qm_evaluator_name() const override { return "geometry"; }
        void check(const cpu::Frame& frame, double shift) const
        {
            ASSERT_EQ(frame.nlocal(), real + 1);
            const auto x = frame.span(kAtom_x);
            for (int i = 0; i < real; ++i)
                EXPECT_DOUBLE_EQ(x[i], 1. - i + (i == 1 ? shift : 0.));
            const double q = 2. - real + (real == 2 ? shift : 0.);
            EXPECT_DOUBLE_EQ(x[real], .75 * q + .25 * (1. - real));
        }
        void prepare(const cpu::BuildContext& ctx) override { check(ctx.frame, 0.); }
        void evaluate(const cpu::LaunchContext& ctx) override
        {
            check(ctx.frame, -.015625);
            EXPECT_FALSE(ctx.forces_requested);
            ctx.frame.meta.get(kEnergy) = real;
        }
    };
    for (bool periodic : {false, true})
    {
        Probe high(2);
        Probe model(2);
        Probe intermediate(3);
        cpu::Frame f(4);
        if (periodic)
            f.box = cpu::Box::cubic(16);
        for (auto key : {cpu::kAtomQm, cpu::kAtomQmIntermediate})
        {
            f.block("atoms").insert(key.key,
                                    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        }
        for (int i = 0; i < 4; ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_x)[i] = 1 - i + (periodic && i > 1 ? 16 : 0);
            f.span(kAtom_atomic_number)[i] = f.span(kAtom_type)[i] = 1;
            f.span(cpu::kAtomQm)[i] = static_cast<int>(i < 2);
            f.span(cpu::kAtomQmIntermediate)[i] = static_cast<int>(i < 3);
        }
        f.rebuild_tag_index(0, 4);
        f.add_bond(2, 3, 1);
        f.add_bond(3, 4, 1);
        test::ListedFrame fixture(f, 5);
        auto& ctx = fixture.context;
        cpu::QmmmOniom term{{{1, 1, 0, 1}}, 5};
        term.set_link_scale(.25);
        term.set_evaluator_ref(high);
        term.set_middle_evaluators_ref(intermediate, model);
        term.build({ctx, f});
        f.span(kAtom_x)[1] = periodic ? 15.984375 : -.015625;
        term.launch({ctx, f, 0, 0, false});
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 3.);
        EXPECT_DOUBLE_EQ(f.span(kAtom_x)[1], periodic ? 15.984375 : -.015625);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
    }
}

TEST(QmmmOniom, BuildRejectsZeroMinimumImageLink)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(16);
    f.block("atoms").insert("qm", cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = 16 * i;
        f.span(kAtom_atomic_number)[i] = f.span(kAtom_type)[i] = 1;
        f.span(cpu::kAtomQm)[i] = static_cast<int>(i == 0);
    }
    f.rebuild_tag_index(0, 2);
    f.add_bond(1, 2, 1);
    cpu::Context ctx;
    cpu::QmmmOniom term{{{1, 1, 0, 1}}, 5};
    term.set_evaluator(cpu::semiempirical::DFTB2{cpu::semiempirical::DftbSkSet::MioSketch});
    EXPECT_THROW(term.build({ctx, f}), std::invalid_argument);
}
