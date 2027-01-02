/// @file tests/cpu/semiempirical/test_xtb_system.cpp
#include "../../../src/cpu/semiempirical/xtb_system.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/units/frame.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
namespace qm = atv_test::semiempirical;

namespace
{
template <class Method>
void require_full_rows(Method& method)
{
    auto frame = qm::make_water();
    frame.box = cpu::Box{};
    cpu::Context empty;
    EXPECT_THROW(method.build({empty, frame}), std::invalid_argument);

    cpu::FramePairs half(frame, 3., cpu::NeighborListMode::Half);
    EXPECT_THROW(method.build({half.context().runtime, frame}), std::invalid_argument);

    // Both O-H bonds fit, but neither H row includes the other H.
    cpu::FramePairs pairs(frame, 1.1, cpu::NeighborListMode::Full);
    auto ctx = pairs.context();
    method.build({ctx.runtime, frame});
    frame.meta.get(kEnergy) = 42.;
    frame.span(kAtom_charge)[0] = 3.;
    frame.span(kAtom_fx)[1] = 7.;
    qm::expect_throw_has<std::runtime_error>([&] { method.launch({ctx.runtime, frame, 0, 0}); },
                                             {"NeighborList", "entire molecule"});
    // A complete-looking row can repeat one partner in place of another.
    cpu::FramePairs full(frame, 3., cpu::NeighborListMode::Full);
    auto list = *full.context().runtime.md.full_pair_list;
    auto& runtime = full.context().runtime;
    runtime.md.full_pair_list = &list;
    const int first = list.firstneigh[0];
    list.neighbors[first] = list.neighbors[first + 1];
    qm::expect_throw_has<std::runtime_error>([&] { method.launch({runtime, frame, 0, 1, false}); },
                                             {"NeighborList", "entire molecule"});
    EXPECT_EQ(frame.meta.get(kEnergy), 42.);
    EXPECT_EQ(frame.span(kAtom_charge)[0], 3.);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 7.);
    EXPECT_TRUE(method.last_charges().empty());
}

template <class Method>
void check_molecular_cutoff(Method& method)
{
    // The same 1 Angstrom H-H bond in the primary cell, translated by
    // one image and crossing a face. Skin supplies both rows in every case.
    for (int geometry : {0, 1, 2})
    {
        SCOPED_TRACE(geometry);
        auto input = qm::make_h2(1.);
        units::annotate(input, "electronic");
        input.rebuild_tag_index(0, 2);
        if (geometry == 2)
        {
            input.span(kAtom_x)[0] = 19.5;
            input.span(kAtom_x)[1] = .5;
        }
        input.span(kAtom_image)(0, 0) = geometry == 1;
        input.span(kAtom_image)(1, 0) = geometry != 0;
        for (bool nano : {false, true})
        {
            SCOPED_TRACE(nano);
            const auto frame = nano ? units::convert(input, "nano") : input;
            const double radius = nano ? .1 : 1.;
            for (double cutoff : {std::nextafter(radius, 2.), radius, std::nextafter(radius, 0.)})
            {
                SCOPED_TRACE(cutoff);
                cpu::NeighborList<> list(cutoff, .3 * radius);
                cpu::FramePairs pairs(frame, list);
                auto ctx = pairs.context();
                units::annotate(ctx.frame, nano ? "nano" : "electronic");
                ctx.runtime.exec.input_geometry = nano ? &input : nullptr;
                for (int i = 0; i < 2; ++i)
                {
                    ctx.frame.span(kAtom_atomic_number)[i] = 1;
                    ctx.frame.span(kAtom_image)(i, 0) = input.span(kAtom_image)(i, 0);
                }
                method.build({ctx.runtime, ctx.frame});
                if (cutoff < radius)
                {
                    EXPECT_THROW(method.launch(ctx), std::runtime_error);
                    EXPECT_TRUE(method.last_charges().empty());
                    EXPECT_TRUE(std::isnan(method.last_energy()));
                }
                else
                {
                    EXPECT_NO_THROW(method.launch(ctx));
                    EXPECT_EQ(method.last_charges().size(), 2U);
                }
                method.destroy({ctx.runtime, ctx.frame});
            }
        }
    }
}
} // namespace

TEST(GFN1, LaunchChecksCutoffBeforeImageAndUnitRounding)
{
    GFN1 method;
    check_molecular_cutoff(method);
}

TEST(IPEA, LaunchChecksCutoffBeforeImageAndUnitRounding)
{
    IPEA method;
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    check_molecular_cutoff(method);
}

TEST(GFN1, BuildRequiresFullMolecularRows)
{
    GFN1 method;
    require_full_rows(method);
}

TEST(IPEA, BuildRequiresFullMolecularRows)
{
    IPEA method;
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    require_full_rows(method);
    EXPECT_TRUE(std::isnan(method.last_vip()));
    EXPECT_TRUE(std::isnan(method.last_vea()));
}

TEST(XtbSystem, EvaluateUsesThePrivateMoleculeWhenTheParentHasDifferentAtoms)
{
    auto parent = qm::make_h2();
    cpu::FramePairs pairs(parent, 2., cpu::NeighborListMode::Full);
    auto& runtime = pairs.context().runtime;
    auto check = [&](auto& method) {
        auto frame = qm::make_water();
        method.prepare({runtime, frame});
        frame.span(kAtom_x)[1] = 1.1;
        method.evaluate({runtime, frame});
        EXPECT_TRUE(std::isfinite(method.last_energy()));
        EXPECT_EQ(method.last_charges().size(), 3U);
    };
    GFN1 gfn1;
    check(gfn1);
    IPEA ipea;
    check(ipea);
}

namespace
{
using namespace ATV::cpu::semiempirical::internal;

TEST(ShellOverlap, ValueOrthonormalAtOneCenter)
{
    // Normalized exp(-r²/2) times Cartesian squares. The independent
    // coordinate moments of exp(-r²) are <x²> = 1/2 and <x⁴> = 3/4.
    basis::Shell shell;
    shell.l = 2;
    shell.prim = {{0.5, 2.0 * std::pow(std::numbers::pi, -0.75) / std::numbers::sqrt3}};
    const double zero[3]{};
    const ShellOverlap overlap(shell, shell, 0);
    for (int i = 0; i < 5; ++i)
    {
        for (int j = 0; j < 5; ++j)
        {
            double gradient[3];
            EXPECT_NEAR(overlap.value(i, j, zero, gradient), i == j ? 1. : 0., 1e-14);
            for (double component : gradient)
                EXPECT_EQ(component, 0.);
        }
    }
}

TEST(ShellOverlap, ValueAndGradientMatchDisplacedGaussianMoments)
{
    // For alpha = beta = 1/2 the product is centered at the midpoint.
    // With D=A-B=(x,y,z), factor out exp(-D²/4). Integrating each
    // axis independently gives s-dxy = xy/2, px-dxy = sqrt(2)y(2-x²)/4,
    // dxy-dxy = (1-x²/2)(1-y²/2). Below are the values and derivatives
    // including the derivative of the common exponential at (1,2,-1).
    const double d[] = {1., 2., -1.};
    const double reverse[] = {-1., -2., 1.};
    const double root = std::numbers::sqrt2;
    const double normal = std::pow(std::numbers::pi, -0.75);
    const double norm[] = {normal, root * normal, 2. * normal / std::numbers::sqrt3};
    const int index[] = {0, 0, 2};
    const double values[] = {1., 0.5 * root, -0.5};
    const double slopes[][3] = {{0.5, -0.5, 0.5}, {-1.25 * root, -0.25 * root, 0.25 * root}, {1.25, -0.5, -0.25}};
    const double factor = std::exp(-1.5);
    basis::Shell b;
    b.l = 2;
    b.prim = {{0.5, norm[2]}};
    for (int l = 0; l <= 2; ++l)
    {
        basis::Shell a;
        a.l = l;
        a.prim = {{0.5, norm[l]}};
        double da[3];
        double db[3];
        EXPECT_NEAR(ShellOverlap(a, b, 6.).value(index[l], 2, d, da), values[l] * factor, 1e-14);
        EXPECT_NEAR(ShellOverlap(b, a, 6.).value(2, index[l], reverse, db), values[l] * factor, 1e-14);
        for (int k = 0; k < 3; ++k)
        {
            EXPECT_NEAR(da[k], slopes[l][k] * factor, 1e-14);
            EXPECT_NEAR(db[k], -slopes[l][k] * factor, 1e-14);
        }
    }
}
} // namespace
