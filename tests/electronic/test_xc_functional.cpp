/// @file tests/electronic/test_xc_functional.cpp
/// @brief Unit tests of electronic/xc_functional.h: the request, input and
///        output validation of the non-virtual `XcFunctional::evaluate`
///        (unwritten derivatives, unsupported order or spin, invalid batch
///        shapes and nonfinite input). `Incomplete` (below) and
///        `cpu::xc::BuiltinXc` are only concrete providers.

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/xc_functional.h"

using namespace ATV::electronic;

namespace {
/// Provider that writes the energy density but never a derivative.
class Incomplete final : public XcFunctional {
  public:
    XcIngredients ingredients() const noexcept override {
        return XcIngredients::Rho;
    }
    bool supports(XcSpin, XcOrder order) const noexcept override {
        return order != XcOrder::Second;
    }

  protected:
    void evaluate_batch(const XcBatch&, XcOrder, XcOutput& out) const override {
        std::fill(out.energy_density.begin(), out.energy_density.end(), 0.0);
        // Deliberately omit the derivatives; they must never silently become zero.
    }
};
} // namespace

TEST(XcFunctional, EvaluateRejectsUnwrittenRequestedDerivatives) {
    std::array<double, 1> a{0.5}, e{}, va{}, vb{};
    XcBatch in;
    in.rho_alpha = a;
    in.rho_beta = a;
    XcOutput out{e, va, vb};
    Incomplete f;
    EXPECT_THROW(f.evaluate(in, XcOrder::First, out), std::runtime_error);
    EXPECT_NO_THROW(f.evaluate(in, XcOrder::Energy, out));
}

TEST(XcFunctional, EvaluateRejectsUnsupportedOrderAndInvalidSpin) {
    std::array<double, 1> a{0.5}, e{}, va{}, vb{};
    XcBatch in;
    in.rho_alpha = a;
    in.rho_beta = a;
    XcOutput out{e, va, vb};
    Incomplete f;
    EXPECT_THROW(f.evaluate(in, XcOrder::Second, out), std::invalid_argument);
    in.spin = static_cast<XcSpin>(-1);
    EXPECT_THROW(f.evaluate(in, XcOrder::Energy, out), std::invalid_argument);
}

TEST(XcFunctional, EvaluateRejectsInvalidBatchBeforeWritingOutput) {
    std::array<double, 1> a{0.5}, e{42.0};
    XcBatch in;
    in.rho_alpha = a;
    XcOutput out;
    out.energy_density = e;
    EXPECT_THROW(ATV::cpu::xc::BuiltinXc(ATV::cpu::xc::XCType::LSDA)
                     .evaluate(in, XcOrder::Energy, out),
                 std::invalid_argument);
    EXPECT_EQ(e[0], 42.0);
    in.rho_beta = a;
    // Input is now valid; an incomplete output shape must still reject before
    // poisoning the valid energy span with NaNs.
    EXPECT_THROW(ATV::cpu::xc::BuiltinXc(ATV::cpu::xc::XCType::LSDA)
                     .evaluate(in, XcOrder::First, out),
                 std::invalid_argument);
    EXPECT_EQ(e[0], 42.0);
    a[0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(ATV::cpu::xc::BuiltinXc(ATV::cpu::xc::XCType::LSDA)
                     .evaluate(in, XcOrder::Energy, out),
                 std::invalid_argument);
    EXPECT_EQ(e[0], 42.0);
}
