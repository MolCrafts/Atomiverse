#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/rhf.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::scf;

TEST(ADC, Adc2RequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.adc2()), std::runtime_error);
}

TEST(ADC, Adc2xRequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.adc2x()), std::runtime_error);
}

TEST(ADC, CvsIpAdc2RejectsNonpositiveCoreCount)
{
    RHF hf{BasisSet::STO3G};
    ADC adc{hf};
    EXPECT_THROW(static_cast<void>(adc.cvs_ip_adc2(0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(adc.cvs_ip_adc2(-1)), std::invalid_argument);
}

TEST(ADC, CvsIpAdc2RequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.cvs_ip_adc2(1)), std::runtime_error);
}

TEST(ADC, CvsIpAdc2xRejectsNonpositiveCoreCount)
{
    RHF hf{BasisSet::STO3G};
    ADC adc{hf};
    EXPECT_THROW(static_cast<void>(adc.cvs_ip_adc2x(0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(adc.cvs_ip_adc2x(-1)), std::invalid_argument);
}

TEST(ADC, CvsIpAdc2xRequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.cvs_ip_adc2x(1)), std::runtime_error);
}

TEST(ADC, IpAdc2RequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.ip_adc2()), std::runtime_error);
}

TEST(ADC, EaAdc2RequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.ea_adc2()), std::runtime_error);
}

TEST(ADC, EaAdc3RequiresReference)
{
    RHF hf{BasisSet::STO3G};
    EXPECT_THROW(static_cast<void>(ADC{hf}.ea_adc3()), std::runtime_error);
}
