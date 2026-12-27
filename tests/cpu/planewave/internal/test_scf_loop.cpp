#include "atomiverse/cpu/planewave/internal/scf_loop.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"

#include <gtest/gtest.h>
#include <memory>

TEST(ScfLoop, CopyPwParamsPreservesCorrelationCoefficients) {
    using namespace ATV::cpu::pw;
    const auto hydrogen =
        std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1");
    for (bool qe_pw92 : {false, true}) {
        const PW method({hydrogen}, 6, 1, ATV::cpu::xc::XCType::PBE, {},
                        qe_pw92);
        EXPECT_EQ(ATV::cpu::pw::internal::copy_pw_params(method).qe_pw92,
                  qe_pw92);
    }
}
