#include "atomiverse/cuda/scf/adc.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <gtest/gtest.h>

TEST(ADC, CvsIpAdc2RejectsNonpositiveCoreCountBeforeReference)
{
    ATV::cuda::scf::RHF hf;
    ATV::cuda::scf::ADC adc{hf};
    EXPECT_THROW(static_cast<void>(adc.cvs_ip_adc2(ATV::cpu::Frame(0), 0)), std::invalid_argument);
}
