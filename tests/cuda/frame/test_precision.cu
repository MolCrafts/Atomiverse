/// @file tests/cuda/frame/test_precision.cu
/// @brief Unit tests of the CUDA precision contract codecs
///        (`cuda/frame/precision.cuh`): split / load / store of corrected
///        positions, fixed-point force encoding and accumulation, and the
///        device fault record they raise. The suite is `Precision`: the
///        header declares free functions and constants.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;

namespace {

/// @brief Host frame of `n` atoms in an orthorhombic box of edge `L`.
cpu::Frame make_frame(int n, double L) {
    cpu::Frame f(n);
    f.set_nlocal(n);
    f.box.set_cell(Mat3::diagonal(L, L, L));
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] = 1.0 + i;
        f.span(kAtom_y)[i] = 2.0 + i;
        f.span(kAtom_z)[i] = 3.0 + i;
        f.span(kAtom_mass)[i] = 12.0;
        f.span(kAtom_tag)[i] = 41 + i;
        f.span(kAtom_type)[i] = 0;
    }
    f.rebuild_tag_index(0, n);
    return f;
}

/// @brief Device fault record of `frame` (synchronous copy).
cuda::ForceFault read_fault(const cuda::Frame& frame) {
    cuda::ForceFault fault{};
    EXPECT_EQ(cudaMemcpy(&fault, frame.force_fault, sizeof(fault),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return fault;
}

__global__ void drift_k(cuda::pos_t* x, cuda::pos_t* xc, cuda::mixed_t step,
                        int count) {
    const int i = threadIdx.x;
    for (int k = 0; k < count; ++k)
        cuda::store_position(x, xc, i, cuda::load_position(x, xc, i) + step);
}

template <typename T>
__global__ void add_sequence_k(cuda::fixed_t* f, cuda::ForceFault* fault, T a,
                               T b, T c) {
    cuda::add_force(f, 0, a, fault);
    cuda::add_force(f, 0, b, fault);
    cuda::add_force(f, 0, c, fault);
}

__global__ void store_k(cuda::fixed_t* f, cuda::ForceFault* fault, int row,
                        double value) {
    cuda::store_force(f, row, value, fault);
}

} // namespace

TEST(Precision, SplitPositionReconstructsHostCoordinate) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> value(-1.0e4, 1.0e4);
    for (int k = 0; k < 10000; ++k) {
        const double v = value(rng);
        cuda::pos_t hi, lo = 0;
        cuda::split_position(cuda::mixed_t(v), hi, lo);
        const double back = cuda::load_position(&hi, &lo, 0);
        if constexpr (cuda::kPositionCorrection)
            // float + float carries at least 48 significant bits.
            EXPECT_LE(std::abs(back - v), std::abs(v) * std::ldexp(1.0, -47));
        else
            EXPECT_EQ(back, double(cuda::mixed_t(v)));
    }
}

TEST(Precision, StorePositionAccumulatesSubUlpDisplacements) {
    // 1e-6 A is far below half an FP32 ulp at 1000 A (3e-5 A): a coordinate
    // without its correction would never move.
    cpu::Frame host = make_frame(2, 2000.0);
    const double initial[] = {1000.25, 1.0};
    for (int i = 0; i < 2; ++i)
        host.span(kAtom_x)[i] = initial[i];
    cuda::Frame d = cpu::to_cuda(host);
    constexpr int kSteps = 4096;
    constexpr double kStep = 1.0e-6;
    drift_k<<<1, 2>>>(d.atoms.x, d.atoms.x_corr, cuda::mixed_t(kStep), kSteps);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cuda::to_cpu(d, host);
    // At 1 Å the increment is representable even in FP32, so a no-op fails.
    for (int i = 0; i < 2; ++i) {
        cuda::mixed_t expected = initial[i];
        for (int k = 0; k < kSteps; ++k)
            expected += cuda::mixed_t(kStep);
        EXPECT_NEAR(host.span(kAtom_x)[i], expected, 1.0e-7);
    }
    cuda::destroy(d);
}

TEST(Precision, AddForceSurvivesCancellation) {
    cpu::Frame host = make_frame(1, 10.0);
    cuda::Frame d = cpu::to_cuda(host);
    // In floating point 1e5 + 1e-6 rounds the small term away before the
    // cancellation; the fixed-point sum keeps it to one resolution step per
    // contribution, whatever the order.
    add_sequence_k<double>
        <<<1, 1>>>(d.atoms.fx, d.force_fault, 1.0e5, 1.0e-6, -1.0e5);
    add_sequence_k<float>
        <<<1, 1>>>(d.atoms.fy, d.force_fault, 1.0e5f, 1.0e-6f, -1.0e5f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cuda::to_cpu(d, host);
    EXPECT_NEAR(host.span(kAtom_fx)[0], 1.0e-6,
                3 * cuda::kForceFixedResolution);
    // FP32 contributions are scaled in FP32: 1e-6 keeps FP32 relative
    // precision, 1e5 is an exact multiple of its own rounding.
    EXPECT_NEAR(host.span(kAtom_fy)[0], 1.0e-6, 1.0e-12);
    EXPECT_EQ(read_fault(d).kinds, 0u);
    cuda::destroy(d);
}

TEST(Precision, EncodeForceRejectsOutOfRangeAndTruncatesTowardZero) {
    const double limit = cuda::kFixedLimit * cuda::kForceFixedResolution;
    // OpenMM's range: 2^63 / 2^32 = 2^31 kJ/mol/nm.
    EXPECT_NEAR(limit, 2147483648.0 / cuda::kKjPerMolNmPerEvPerAngstrom,
                1.0e-3);
    cuda::fixed_t word{};
    EXPECT_TRUE(cuda::encode_force(0.999 * limit, word));
    EXPECT_TRUE(cuda::encode_force(-0.999 * limit, word));
    EXPECT_FALSE(cuda::encode_force(1.001 * limit, word));
    EXPECT_FALSE(cuda::encode_force(-1.001 * limit, word));
    EXPECT_FALSE(cuda::encode_force(std::nan(""), word));
    EXPECT_FALSE(
        cuda::encode_force(std::numeric_limits<double>::infinity(), word));
    EXPECT_FALSE(
        cuda::encode_force(std::numeric_limits<float>::infinity(), word));
    // Truncation toward zero is symmetric and below one resolution step.
    cuda::fixed_t up{}, down{};
    ASSERT_TRUE(cuda::encode_force(1.234567890123, up));
    ASSERT_TRUE(cuda::encode_force(-1.234567890123, down));
#if defined(ATV_CUDA_PRECISION_DOUBLE)
    EXPECT_EQ(up.coarse, -down.coarse);
    EXPECT_EQ(up.residual, -down.residual);
    EXPECT_EQ(up.coarse,
              static_cast<long long>(1.234567890123 * cuda::kForceFixedScale));
#else
    EXPECT_EQ(up, -down);
#endif
    EXPECT_LE(std::abs(cuda::decode_force<double>(up) - 1.234567890123),
              cuda::kForceFixedResolution);
#if defined(ATV_CUDA_PRECISION_DOUBLE)
    EXPECT_DOUBLE_EQ(1.234567890123, cuda::decode_force<double>(up));
#else
    EXPECT_GE(1.234567890123, cuda::decode_force<double>(up));
#endif
}

TEST(Precision, AddForceRaisesAccumulationFaultOnWrap) {
    cpu::Frame host = make_frame(2, 10.0);
    cuda::Frame d = cpu::to_cuda(host);
    // Each contribution fits; their sum leaves the signed 64-bit range.
    add_sequence_k<double>
        <<<1, 1>>>(d.atoms.fz + 1, d.force_fault, 1.5e6, 1.5e6, 0.0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const cuda::ForceFault fault = read_fault(d);
    EXPECT_EQ(fault.kinds, cuda::ForceFault::kAccumulation);
    EXPECT_EQ(fault.row, 0); // row relative to the pointer passed (fz + 1)
    EXPECT_THROW(cuda::to_cpu(d, host), std::runtime_error);
    cuda::destroy(d);
}

TEST(Precision, StoreForceRaisesConversionFaultOnNan) {
    cpu::Frame host = make_frame(2, 30.0);
    cuda::Frame d = cpu::to_cuda(host);
    store_k<<<1, 1>>>(d.atoms.fx, d.force_fault, 1, std::nan(""));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(read_fault(d).kinds, cuda::ForceFault::kConversion);
    cuda::destroy(d);
}

#if defined(ATV_CUDA_PRECISION_DOUBLE)
namespace {
__global__ void contend_k(cuda::fixed_t* force, cuda::ForceFault* fault,
                          int permutation) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int index =
        permutation == 0
            ? thread
            : (permutation == 1 ? 767 - thread : (thread * 101) % 768);
    constexpr double values[] = {-0.04185794752139746, 0.04153052211364241,
                                 0.00021663280812055216};
    cuda::DeferredForceAdds<1> adds;
    adds.add(0, force, 0, values[index % 3], fault);
    adds.check(fault);
}

// Each lane controls the order of its deposits. Concurrent deposits of
// two large forces of the same sign would legitimately exceed the range.
__global__ void opposing_k(cuda::fixed_t* force, cuda::ForceFault* fault) {
    const int i = threadIdx.x;
    const double sign = (i & 1) ? -1. : 1.;
    const double first = sign * ((i & 2) ? -1200000. : 1200001.);
    const double second = sign - first;
    for (int pair = 0; pair < 50000; ++pair) {
        if (i & 4) {
            cuda::add_force_owned(force, i, first, fault);
            cuda::add_force_owned(force, i, second, fault);
        } else {
            cuda::add_force(force, i, first, fault);
            cuda::add_force(force, i, second, fault);
        }
    }
}

__global__ void fault_k(cuda::fixed_t* force, cuda::ForceFault* fault) {
    force[0] = {0, LLONG_MAX};
    cuda::add_fixed(force, 0, {0, 1}, fault);
}

__global__ void consume_k(cuda::fixed_t* force, cuda::ForceFault* fault,
                          const std::int64_t* tags) {
    if (cuda::forces_consumable(fault, tags, 17))
        force[0] = {};
}
} // namespace

TEST(Precision, AddForceMaintainsBothWordsUnderContention) {
    auto host = make_frame(3, 10.);
    cuda::Frame d = cpu::to_cuda(host);
    for (int i = 0; i < 3; ++i)
        contend_k<<<6, 128>>>(d.atoms.fx + i, d.force_fault, i);
    cuda::fixed_t words[3];
    ASSERT_EQ(
        cudaMemcpy(words, d.atoms.fx, sizeof(words), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(read_fault(d).kinds, 0u);
    EXPECT_EQ(words[0], words[1]);
    EXPECT_EQ(words[0], words[2]);
    constexpr double exact =
        (-0.04185794752139746 + 0.04153052211364241) + 0.00021663280812055216;
    EXPECT_NEAR(cuda::decode_force<double>(words[0]), 256 * exact, 1.e-16);
    cuda::destroy(d);
}

TEST(Precision, AddForceCarriesWholeTicksBeforeOpposingDeposits) {
    auto host = make_frame(8, 10.);
    cuda::Frame d = cpu::to_cuda(host);
    opposing_k<<<1, 8>>>(d.atoms.fx, d.force_fault);
    cuda::fixed_t words[8];
    ASSERT_EQ(
        cudaMemcpy(words, d.atoms.fx, sizeof(words), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(read_fault(d).kinds, 0u);
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(words[i], words[i & 1]);
        EXPECT_DOUBLE_EQ(cuda::decode_force<double>(words[i]),
                         (i & 1) ? -50000. : 50000.);
    }
    cuda::destroy(d);
}

TEST(Precision, ForcesConsumableRefusesResidualOverflow) {
    auto host = make_frame(1, 10.);
    cuda::Frame d = cpu::to_cuda(host);
    fault_k<<<1, 1>>>(d.atoms.fx, d.force_fault);
    consume_k<<<1, 1>>>(d.atoms.fx, d.force_fault, d.atoms.tag);
    const auto fault = read_fault(d);
    EXPECT_EQ(fault.kinds, cuda::ForceFault::kAccumulation);
    EXPECT_EQ(fault.step, 17);
    EXPECT_EQ(fault.tag, 41);
    EXPECT_THROW(cuda::to_cpu(d, host), std::runtime_error);
    cuda::destroy(d);
}
#endif

#if defined(ATV_CUDA_PRECISION_DOUBLE)
namespace {
__global__ void carry_k(cuda::fixed_t* force, cuda::ForceFault* fault, int sign,
                        bool owned) {
    const double tick = sign * cuda::kForceFixedResolution / 1024;
    if (owned) {
        for (int i = 0; i < 1024; ++i)
            cuda::add_force_owned(force, 0, tick, fault);
    } else {
        cuda::DeferredForceAdds<1> adds;
        adds.add(0, force, 0, tick, fault);
        adds.check(fault);
    }
}
} // namespace

TEST(Precision, AddForceDetectsResidualOnlyCarryAtBothLimits) {
    for (int sign : {-1, 1}) {
        for (bool owned : {false, true}) {
            auto host = make_frame(1, 10.);
            cuda::Frame d = cpu::to_cuda(host);
            const cuda::fixed_t initial{sign * LLONG_MAX, 0};
            ASSERT_EQ(cudaMemcpy(d.atoms.fx, &initial, sizeof(initial),
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            carry_k<<<owned ? 1 : 8, owned ? 1 : 128>>>(
                d.atoms.fx, d.force_fault, sign, owned);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(read_fault(d).kinds, cuda::ForceFault::kAccumulation);
            cuda::destroy(d);
        }
    }
}
#endif
