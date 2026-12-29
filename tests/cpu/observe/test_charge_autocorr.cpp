#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/charge_autocorr.h"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

using namespace ATV;

TEST(ChargeChargeAutocorr, ConstructorRejectsInvalidSourceAndWindow)
{
    cpu::md::ConstPotBO bo(1);
    EXPECT_THROW(cpu::ChargeChargeAutocorr(nullptr), std::invalid_argument);
    EXPECT_THROW(cpu::ChargeChargeAutocorr(&bo, 0), std::invalid_argument);
    EXPECT_THROW(cpu::ChargeChargeAutocorr(&bo, 1, 0), std::invalid_argument);
    EXPECT_THROW(cpu::ChargeChargeAutocorr(&bo, 1, std::numeric_limits<int>::max()), std::invalid_argument);
}

TEST(ChargeChargeAutocorr, LaunchStridesAndCentersOnlyRetainedSamples)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(40);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i + 1;
        f.span(kAtom_z)[i] = i;
    }
    cpu::Context ctx;
    cpu::md::ConstPotBO bo(1);
    bo.add_electrode(1, 0);
    bo.set_neutrality(ATV::md::ElectrodeNeutrality::None);
    bo.build({ctx, f});
    cpu::ChargeChargeAutocorr obs(&bo, 2, 2);
    EXPECT_EQ(obs.C0(), 0);
    // One site at zero potential: Q = -q_ion erf(1)/sqrt(2/pi).
    for (int i = 0; i <= 6; ++i)
    {
        f.span(kAtom_charge)[1] = -i * std::sqrt(2 / std::numbers::pi) / std::erf(1.);
        bo.launch({ctx, f, 0, i});
        obs.launch({ctx, f, 0, i});
        EXPECT_EQ(obs.n_samples(), std::min(i / 2 + 1, 3));
        if (i == 0)
        {
            EXPECT_EQ(obs.C_lag(1), 0);
        }
    }
    // Retained 2,4,6.
    EXPECT_NEAR(obs.C0(), 8. / 3, 1e-12);
    EXPECT_NEAR(obs.C_lag(1), 0, 1e-12);
    EXPECT_NEAR(obs.C_lag(2), -4, 1e-12);
    EXPECT_EQ(obs.C_lag(-1), 0);
    EXPECT_EQ(obs.C_lag(3), 0);
}
