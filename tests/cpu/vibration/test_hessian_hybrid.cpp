/// @file tests/cpu/vibration/test_hessian_hybrid.cpp
/// @brief Unit test of `cpu::vib::Hessian` (cpu/vibration/hessian.h) with
///        electronic methods: `build()` accepts each as the force source.

#include <gtest/gtest.h>

#include <utility>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/vibration/hessian.h"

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

TEST(Hessian, GFN0KeepsTheMoleculeWholeAcrossNeighborRebuilds)
{
    using namespace ATV;
    auto water = atv_test::semiempirical::make_water();
    auto open = water;
    open.box = {};
    for (double skin : {0.3, 0.0})
    {
        SCOPED_TRACE(skin);
        cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
        hess.set_neighbor(cpu::NeighborList<>{22., skin});
        hess.on(vib::Phase::force).add(cpu::semiempirical::GFN0{});
        hess.build();
        const auto reference = hess.run(open);
        const auto boxed = hess.run(water);
        ASSERT_EQ(boxed.frequencies.size(), 3U);
        ASSERT_EQ(reference.frequencies.size(), 3U);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(boxed.frequencies(i), reference.frequencies(i), 1.e-6); // cm^-1
        for (int i = 0; i < 9; ++i)
        {
            for (int j = 0; j < 9; ++j)
                EXPECT_NEAR(boxed.hessian(i, j), reference.hessian(i, j), 1.e-8); // eV/Angstrom^2
        }
    }
}
