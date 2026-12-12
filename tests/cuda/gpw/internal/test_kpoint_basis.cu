/// @file tests/cuda/gpw/internal/test_kpoint_basis.cu
/// @brief Unit tests of `cuda::gpw::internal::KpointBasisDevice`
///        (cuda/gpw/internal/kpoint_basis.cuh): the constructor rejects an
///        empty or inconsistent host Bloch basis grid before any upload.
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cuda/gpw/internal/kpoint_basis.cuh"

#include <gtest/gtest.h>
#include <stdexcept>

using ATV::cuda::gpw::internal::KpointBasisDevice;

TEST(KpointBasisDevice, ConstructorRejectsEmptyOrInconsistentBasisGrid) {
    ATV::cpu::gpw::internal::KpointBasisGrid kbg;
    EXPECT_THROW(KpointBasisDevice(nullptr, kbg), std::invalid_argument);
    kbg.nb = 2;
    kbg.npts = 10;
    kbg.chi.resize(1);
    EXPECT_THROW(KpointBasisDevice(nullptr, kbg), std::invalid_argument);
}
