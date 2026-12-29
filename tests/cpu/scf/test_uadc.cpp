#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/uhf.h"
#include <gtest/gtest.h>

namespace ATV::cpu::scf
{
TEST(UADC, CvsIpAdc2RequiresConvergedReference)
{
    const UHF mf(BasisSet::STO3G, 5, 4, 1);
    EXPECT_THROW((void)ADC<UHF>{mf}.cvs_ip_adc2(1), std::runtime_error);
}

TEST(UADC, CvsIpAdc2RejectsApproximateIntegrals)
{
    UHF mf(BasisSet::STO3G, 5, 4, 1);
    mf.set_coulomb(Coulomb::RI);
    EXPECT_THROW((void)ADC<UHF>{mf}.cvs_ip_adc2(std::nullopt), std::invalid_argument);
}
} // namespace ATV::cpu::scf
