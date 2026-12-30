/// @file tests/cpu/path/test_string_method.cpp
/// @brief Unit tests of `cpu::path::StringMethod` (cpu/path/string_method.h).
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/string_method.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include "../../support/model_surfaces.h"

using namespace ATV;
using atv_test::FrameFunction;

namespace
{

cpu::Frame at(double x, double y)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = x;
    f.span(kAtom_y)[0] = y;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(100.0);
    return f;
}

} // namespace

TEST(StringMethod, RunReparameterizesImagesToEqualArcLength)
{
    cpu::path::StringMethod sm(/*n_images*/ 5, /*step*/ 1e-9, /*max_iter*/ 1,
                               /*f_tol*/ 1e30);
    sm.set_evaluator(atv_test::muller_brown_surface());
    // Endpoints of a straight line
    sm.run(at(0, 0), at(4, 0));
    // Arc lengths between consecutive images should be nearly equal
    std::vector<double> s;
    for (int i = 1; i < sm.n_images(); ++i)
    {
        cpu::Frame a(1);
        cpu::Frame b(1);
        sm.image(i - 1, a);
        sm.image(i, b);
        const double dx = b.span(kAtom_x)[0] - a.span(kAtom_x)[0];
        const double dy = b.span(kAtom_y)[0] - a.span(kAtom_y)[0];
        s.push_back(std::hypot(dx, dy));
    }
    const double mean = (s[0] + s[1] + s[2] + s[3]) / 4.0;
    for (double d : s)
        EXPECT_NEAR(d, mean, 1e-6 * mean + 1e-9);
}

TEST(StringMethod, ConstructorRejectsInvalidControls)
{
    using cpu::path::StringMethod;
    EXPECT_THROW(StringMethod(2), std::invalid_argument);
    EXPECT_THROW(StringMethod(3, INFINITY), std::invalid_argument);
    EXPECT_THROW(StringMethod(3, 1, 0), std::invalid_argument);
    EXPECT_THROW(StringMethod(3, 1, 1, NAN), std::invalid_argument);
}

TEST(StringMethod, RunRejectsInvalidEndpointsAndOutputs)
{
    cpu::path::StringMethod sm;
    EXPECT_THROW(sm.run(at(0, 0), at(1, 0)), std::runtime_error);
    sm.set_evaluator(atv_test::muller_brown_surface());
    EXPECT_THROW(sm.run(cpu::Frame(), cpu::Frame()), std::invalid_argument);
    EXPECT_THROW(sm.run(cpu::Frame(2), at(1, 0)), std::invalid_argument);
    EXPECT_THROW(sm.run(at(NAN, 0), at(1, 0)), std::invalid_argument);
    cpu::Frame fixed = at(0, 0);
    fixed.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    EXPECT_THROW(sm.run(fixed, at(1, 0)), std::invalid_argument);
    sm.set_evaluator(FrameFunction{[](cpu::Frame& f) { f.span(kAtom_fz)[0] = NAN; }});
    EXPECT_THROW(sm.run(at(0, 0), at(1, 0)), std::domain_error);
    EXPECT_THROW(sm.max_energy(), std::runtime_error);
}

TEST(StringMethod, RunCountsUpdatesAndReevaluatesRedistributedImages)
{
    cpu::path::StringMethod sm(3, 0.25, 2, 0.1);
    sm.set_evaluator(FrameFunction{[](cpu::Frame& f) {
        f.meta.get(kEnergy) = -f.span(kAtom_y)[0];
        f.span(kAtom_fx)[0] = f.span(kAtom_fz)[0] = 0;
        f.span(kAtom_fy)[0] = 1;
    }});
    EXPECT_EQ(sm.run(at(0, 0), at(1, 0)), 2);
    EXPECT_FALSE(sm.converged());
    cpu::Frame middle;
    sm.image(1, middle);
    EXPECT_DOUBLE_EQ(middle.span(kAtom_y)[0], 0.5);
    EXPECT_DOUBLE_EQ(sm.energy(1), -0.5);
    EXPECT_DOUBLE_EQ(sm.max_energy(), 0.);
    sm.set_convergence(2);
    EXPECT_EQ(sm.run(at(0, 0), at(1, 0)), 1);
    EXPECT_TRUE(sm.converged());
}

TEST(StringMethod, RunBoundsSteepUpdatesSymmetrically)
{
    cpu::path::StringMethod sm(4, 1., 1, 0.);
    sm.set_evaluator(FrameFunction{[](cpu::Frame& f) {
        f.meta.get(kEnergy) = -10 * f.span(kAtom_y)[0];
        f.span(kAtom_fx)[0] = f.span(kAtom_fz)[0] = 0;
        f.span(kAtom_fy)[0] = 10;
    }});
    sm.run(at(0, 0), at(3, 0));
    // Segments after limiting have lengths sqrt(1.25), 1, sqrt(1.25).
    const double outer = std::sqrt(1.25);
    const double y = 0.5 * (2 * outer + 1) / (3 * outer);
    for (int i : {1, 2})
    {
        cpu::Frame image;
        sm.image(i, image);
        EXPECT_NEAR(image.span(kAtom_y)[0], y, 1e-7);
    }
}

TEST(StringMethod, ProjectedForceKeepsLastInputSeparateFromPhysicalOutput)
{
    cpu::path::StringMethod sm(3, 0.125, 2, 0.);
    sm.set_evaluator(atv_test::double_well_surface());
    sm.run(at(-1, 1), at(1, 1));
    EXPECT_EQ(sm.projected_force(1), (std::vector<double>{0, -0.875, 0}));
    cpu::Frame image;
    sm.image(1, image);
    EXPECT_DOUBLE_EQ(image.span(kAtom_fy)[0], -0.875 * 0.875);
}

TEST(StringMethod, ProjectedForceRejectsMissingAndNonInteriorImages)
{
    cpu::path::StringMethod sm(3, 0.125, 1);
    sm.set_evaluator(atv_test::double_well_surface());
    EXPECT_THROW(sm.projected_force(1), std::runtime_error);
    sm.run(at(-1, 0), at(1, 0));
    for (int i : {-1, 0, 2, 3})
        EXPECT_THROW(sm.projected_force(i), std::out_of_range);
    EXPECT_THROW(sm.run(at(1e100, 0), at(0, 0)), std::domain_error);
    EXPECT_THROW(sm.projected_force(1), std::runtime_error);
}

TEST(StringMethod, RunPreservesCollapsedBandAndUsesFullForceAtZeroChord)
{
    cpu::path::StringMethod sm(5, 0.125, 1, 1.);
    sm.set_evaluator(atv_test::double_well_surface());
    sm.run(at(0, 0), at(0, 0));
    EXPECT_TRUE(sm.converged());
    EXPECT_DOUBLE_EQ(sm.energy(2), 1.);
    // Three evolved interior images coincide at the middle arc target.
    sm.run(at(0, 1), at(0, 1));
    EXPECT_FALSE(sm.converged());
    EXPECT_EQ(sm.projected_force(2), (std::vector<double>{0, -1, 0}));
    for (int i = 0; i < 5; ++i)
    {
        cpu::Frame image;
        sm.image(i, image);
        EXPECT_DOUBLE_EQ(image.span(kAtom_y)[0], 0.875 + std::abs(i - 2) / 16.);
    }
}

TEST(StringMethod, RunRebuildsNeighborListAndKeepsContinuousCoordinates)
{
    // A dimer whose second atom crosses the periodic boundary on the way.
    cpu::Frame a(2);
    a.box = cpu::Box::cubic(10);
    for (int i : {0, 1})
    {
        a.span(kAtom_tag)[i] = i + 1;
        a.span(kAtom_type)[i] = 1;
        a.span(kAtom_mass)[i] = 1;
    }
    a.span(kAtom_x)[0] = 8;
    a.span(kAtom_x)[1] = 9.2;
    cpu::Frame b = a;
    b.span(kAtom_x)[1] = 10.4;
    cpu::path::StringMethod sm(4, 1e-9, 1, 0);
    sm.set_neighbor(cpu::NeighborList<>{2.5, .3});
    auto shifted = cpu::PairLJCut{1, 1, 2.5};
    shifted.set_energy_shift(false);
    sm.set_evaluator(std::move(shifted));
    sm.run(a, b);
    for (int i = 0; i < 4; ++i)
    {
        cpu::Frame image;
        sm.image(i, image);
        const double r = image.span(kAtom_x)[1] - image.span(kAtom_x)[0];
        const double s6 = std::pow(r, -6);
        EXPECT_NEAR(r, 1.2 + .4 * i, 1e-6);
        EXPECT_NEAR(sm.energy(i), 4 * s6 * (s6 - 1), 1e-12);
        EXPECT_NEAR(image.span(kAtom_fx)[1], 24 * s6 * (2 * s6 - 1) / r, 1e-12);
    }
}

TEST(StringMethod, RunRedistributesOnlyMobileRowsAndPreservesReactions)
{
    cpu::Frame a(2);
    a.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    a.span(minimizer::kAtomFixed)[0] = 1;
    a.span(kAtom_x)[0] = .1;
    a.span(kAtom_y)[0] = -0.;
    const StorageReal anchor = a.span(kAtom_x)[0];
    int calls = 0;
    cpu::path::StringMethod sm(4, 1., 1, 11.);
    sm.set_evaluator(FrameFunction{[&](cpu::Frame& f) {
        ++calls;
        EXPECT_EQ(f.span(kAtom_x)[0], anchor);
        EXPECT_TRUE(std::signbit(f.span(kAtom_y)[0]));
        f.meta.get(kEnergy) = -10 * f.span(kAtom_y)[1] - 1e12 * f.span(kAtom_y)[0];
        f.span(kAtom_fy)[0] = 1e12;
        f.span(kAtom_fy)[1] = 10;
    }});
    auto b = a;
    b.span(kAtom_x)[1] = 3;
    sm.run(a, b);
    EXPECT_EQ(calls, 8);
    EXPECT_TRUE(sm.converged());
    EXPECT_EQ(sm.projected_force(1), (std::vector<double>{0, 0, 0, 0, 10, 0}));
    cpu::Frame image;
    sm.image(1, image);
    // The limiter gives a half-unit transverse move. Redistribute over
    // segments of lengths sqrt(1.25), 1, sqrt(1.25).
    const double t = (2 + 1 / std::sqrt(1.25)) / 3;
    EXPECT_NEAR(image.span(kAtom_x)[1], t, 1e-7);
    EXPECT_NEAR(image.span(kAtom_y)[1], .5 * t, 1e-7);
    EXPECT_DOUBLE_EQ(image.span(kAtom_fy)[0], 1e12);
}

TEST(StringMethod, ProjectedForceResetsLocksAtZeroChord)
{
    cpu::Frame f(2);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    cpu::path::StringMethod sm(3, .125, 1, 1.5);
    sm.set_evaluator(FrameFunction{[](cpu::Frame& image) {
        image.span(kAtom_fx)[0] = 1;
        image.span(kAtom_fx)[1] = 2;
    }});
    sm.run(f, f);
    EXPECT_EQ(sm.projected_force(1), (std::vector<double>{1, 0, 0, 2, 0, 0}));
    f.span(minimizer::kAtomFixed)[1] = 1;
    sm.run(f, f);
    EXPECT_TRUE(sm.converged());
    EXPECT_EQ(sm.projected_force(1), (std::vector<double>{1, 0, 0, 0, 0, 0}));
    cpu::Frame middle;
    sm.image(1, middle);
    EXPECT_EQ(middle.span(kAtom_x)[0], .125);
    EXPECT_EQ(middle.span(kAtom_x)[1], 0);
}

TEST(StringMethod, RunRejectsAnchorsThatNeighborRebuildWouldWrap)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[0] = 1;
    f.span(kAtom_x)[0] = 11;
    cpu::path::StringMethod sm(3, .125, 1);
    sm.set_neighbor(cpu::NeighborList<>{2.5, .3});
    sm.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    EXPECT_THROW(sm.run(f, f), std::invalid_argument);
}
