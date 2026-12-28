/// @file tests/cpu/scf/test_mean_field_integrals.cpp
/// @brief Unit tests of `MeanFieldMethod`: the refusals before the integrals are used (src/cpu/scf/mean_field_integrals.cpp).

#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/xc/xc_functional.h"

#include "cpu/scf/mean_field_helpers.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using atv_test::scf::make_h2_frame;

namespace
{

/// @brief I2 at 2.666 Å (iodine carries a def2-ECP).
cpu::Frame i2_frame()
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 53;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_atomic_number)[1] = 53;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 2.666;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

} // namespace

TEST(MeanFieldMethod, RunRejectsX2cWithEcpElementNamingTheElement)
{
    // I2 + x2c + def2-ECP: throws before any SCF work, naming the element.
    auto frame = i2_frame();
    RHF rhf{BasisSet::Def2SVP};
    rhf.set_ecp("def2-ECP");
    rhf.set_x2c(true);
    try
    {
        rhf.calc_energy(frame);
        FAIL() << "expected std::runtime_error";
    }
    catch (const std::runtime_error& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("I (Z=53)"), std::string::npos) << msg;
        EXPECT_NE(msg.find("x2c"), std::string::npos) << msg;
    }
}

TEST(MeanFieldMethod, RunRejectsSoscfForKohnSham)
{
    cpu::Frame f = make_h2_frame();
    RKS rks{BasisSet::STO3G, cpu::xc::XCType::PBE};
    rks.set_soscf(true); // HF-only in this link — no fallback
    EXPECT_THROW(rks.calc_energy(f), std::invalid_argument);
}
