/// @file tests/cpu/vibration/test_hessian_hybrid.cpp
/// @brief Unit test of `cpu::vib::Hessian` (cpu/vibration/hessian.h) with
///        electronic methods: `build()` accepts each as the force source.

#include <gtest/gtest.h>

#include <utility>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/pbc.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/vibration/displace_step.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cpu/vibration/mass_weighting.h"
#include "atomiverse/cpu/vibration/reference_geometry.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

namespace
{

/// @brief `build()` of a Hessian whose only force source is `method` must
///        succeed.
template <typename Method>
void expect_build_accepts_force_method(const char* label)
{
    SCOPED_TRACE(label);
    Method method;
    ATV::cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
    if (method.as_neighbor_consumer())
        hess.set_neighbor(ATV::cpu::NeighborList<>{22., 0.3});
    hess.on(ATV::vib::Phase::force).add(std::move(method));
    EXPECT_NO_THROW(hess.build());
}

} // namespace

/// Every xTB method is accepted as the
/// `vib::Phase::force` source (`validate_components` -> `require_force`).
TEST(Hessian, BuildAcceptsSemiempiricalForceSource)
{
    expect_build_accepts_force_method<ATV::cpu::semiempirical::GFN0>("GFN0");
    expect_build_accepts_force_method<ATV::cpu::semiempirical::GFN1>("GFN1");
    expect_build_accepts_force_method<ATV::cpu::semiempirical::GFN2>("GFN2");
    expect_build_accepts_force_method<ATV::cpu::semiempirical::IPEA>("IPEA");
}

TEST(Hessian, DisplaceStepRestoresReferenceImagesAfterWrapping)
{
    using namespace ATV;
    auto water = atv_test::semiempirical::make_water();
    cpu::md::wrap_owned(water, water.nlocal());
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::vib::HessianWorkspace ws;
    ws.allocate(water.nlocal());
    cpu::vib::ReferenceGeometry{&ws}.launch({ctx, water});
    cpu::vib::DisplaceStep displace{&ws};

    // The -x displacement takes oxygen through the face at x = 0.
    displace.launch({ctx, water, 0, 1});
    cpu::md::wrap_owned(water, water.nlocal());
    ASSERT_EQ(water.span(kAtom_image)(0, 0), -1);
    displace.launch({ctx, water, 0, 2});
    EXPECT_EQ(water.span(kAtom_image)(0, 0), 0);
    EXPECT_EQ(water.span(kAtom_x)[0], 0.);
    EXPECT_EQ(water.span(kAtom_image)(2, 0), -1);
}

TEST(Hessian, MassWeightingUsesContinuousPositionsForRotationProjection)
{
    using namespace ATV;
    auto water = atv_test::semiempirical::make_water();
    water.span(kAtom_x)[2] = -0.25;
    cpu::md::wrap_owned(water, water.nlocal());
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::vib::HessianWorkspace ws;
    ws.allocate(water.nlocal());
    cpu::vib::ReferenceGeometry{&ws}.launch({ctx, water});
    ASSERT_EQ(ws.r0[6], 19.75);
    cpu::vib::MassWeighting{&ws}.launch({ctx, water, 0, ws.final_step()});
    EXPECT_DOUBLE_EQ(ws.r0[6], -0.25);
}
