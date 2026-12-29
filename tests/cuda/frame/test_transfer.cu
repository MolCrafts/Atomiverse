/// @file tests/cuda/frame/test_transfer.cu
/// @brief Unit tests of the host <-> device frame transfer
///        (cuda/frame/transfer.cuh, cpu/frame/transfer.h; both implemented in
///        src/cuda/frame/transfer.cu): `cpu::to_cuda` uploads the per-atom
///        columns and flattens the per-atom topology into device tables,
///        `cuda::to_cpu` brings positions / velocities (and optionally forces)
///        back, `cuda::destroy` frees the device frame.
///
/// The suite is `Transfer`: the header declares free functions.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

using namespace ATV;

namespace
{

/// @brief Host frame of `n` atoms in an orthorhombic box of edge `L`.
cpu::Frame make_frame(int n, double L)
{
    cpu::Frame f(n);
    f.set_nlocal(n);
    f.box.set_cell(Mat3::diagonal(L, L, L));
    for (int i = 0; i < n; ++i)
    {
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

} // namespace

TEST(Transfer, ToCpuRestoresPositionsCopiedByToCuda)
{
    cpu::Frame frame(4);
    auto x = frame.span(kAtom_x);
    auto mass = frame.span(kAtom_mass);
    x[0] = 1.0;
    x[1] = 2.0;
    x[2] = 3.0;
    x[3] = 4.0;
    for (int i = 0; i < 4; ++i)
        mass[i] = 1.0;
    frame.box = cpu::Box::cubic(10.0);

    auto d_frame = cpu::to_cuda(frame);
    EXPECT_NE(d_frame.atoms.d_size, nullptr);

    for (int i = 0; i < 4; ++i)
        x[i] = 0.0;
    cuda::to_cpu(d_frame, frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1.0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[3], 4.0);

    cuda::destroy(d_frame);
}

// A copy from pageable host memory may return before its last bytes reach the
// device. The solvers read a fresh Frame on their own non-blocking streams,
// which do not wait for the default stream that carried the upload.
TEST(Transfer, ToCudaFinishesItsUploadsBeforeReturning)
{
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    int stale = 0;
    for (int trial = 0; trial < 2000; ++trial)
    {
        const double edge = 10.0 + trial;
        auto resident = cpu::to_cuda(make_frame(1, edge));
        cuda::geom_t cell[9];
        ASSERT_EQ(cudaMemcpyAsync(cell, resident.box, sizeof(cell), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        stale += static_cast<int>(cell[0] != edge || cell[4] != edge || cell[8] != edge);
        cuda::destroy(resident);
    }
    EXPECT_EQ(stale, 0);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(Transfer, ToCpuWithoutForcesKeepsHostForces)
{
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10.0);
    frame.span(kAtom_mass)[0] = 1.0;
    frame.span(kAtom_x)[0] = 2.0;
    frame.span(kAtom_fx)[0] = 1.25;
    frame.span(kAtom_fy)[0] = -2.5;
    frame.span(kAtom_fz)[0] = 5.0;
    auto resident = cpu::to_cuda(frame);
    frame.span(kAtom_x)[0] = 0.0;
    cuda::to_cpu(resident, frame, false);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 2.0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 1.25);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -2.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 5.0);
    cuda::destroy(resident);
}

// Positions, velocities and charges may be FP32 on the device. A run must not
// hand back the rounded value of an input that it only read.
TEST(Transfer, ToCpuKeepsInputsTheDeviceStillHoldsUnchanged)
{
    cpu::Frame frame = make_frame(2, 20.0);
    const double given[] = {1.0 / 3.0, 0.4}; // neither is an FP32 number
    for (const auto& key : {kAtom_x, kAtom_vx, kAtom_charge})
    {
        frame.span(key)[0] = given[0];
        frame.span(key)[1] = given[1];
    }
    cuda::Frame device = cpu::to_cuda(frame);
    const auto moved = static_cast<cuda::pos_t>(5.5);
    const auto kicked = static_cast<cuda::mixed_t>(-2.5);
    const auto charged = static_cast<cuda::force_t>(0.25);
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.x + 1, &moved, sizeof(moved), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.vx + 1, &kicked, sizeof(kicked), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.charge + 1, &charged, sizeof(charged), cudaMemcpyHostToDevice));
    cuda::to_cpu(device, frame);
    EXPECT_EQ(frame.span(kAtom_x)[0], given[0]);
    EXPECT_EQ(frame.span(kAtom_vx)[0], given[0]);
    EXPECT_EQ(frame.span(kAtom_charge)[0], given[0]);
    // Mixed precision keeps the uploaded FP32 remainder of 0.4 beside 5.5.
    EXPECT_NEAR(frame.span(kAtom_x)[1], 5.5, 1e-7);
    EXPECT_EQ(frame.span(kAtom_vx)[1], -2.5);
    EXPECT_EQ(frame.span(kAtom_charge)[1], 0.25);
    cuda::destroy(device);
}

TEST(Transfer, ToCpuLeavesColumnsTheCallerDidNotGiveUnset)
{
    cpu::Frame frame = make_frame(3, 20.0);
    auto& atoms = frame.block("atoms");
    const char* const carried[] = {"vx", "vy", "vz", "fx", "fy", "fz", "tag", "charge", "image"};
    for (const char* key : carried)
        atoms.mark_unset(key);

    cuda::Frame device = cpu::to_cuda(frame);
    cuda::to_cpu(device, frame, /*copy_forces=*/false);
    for (const char* key : carried)
        EXPECT_TRUE(atoms.unset(key)) << key;
    // The values are still those of the device.
    EXPECT_EQ(std::as_const(frame).span(kAtom_tag)[2], 43);

    // An atom crossed a face: its count is needed to unwrap the position.
    const ImageInt crossed = 1;
    ATV_CUDA_CHECK(cudaMemcpy(device.atoms.image + 4, &crossed, sizeof(crossed), cudaMemcpyHostToDevice));
    cuda::to_cpu(device, frame);
    EXPECT_FALSE(atoms.unset("image"));
    EXPECT_EQ(frame.span(kAtom_image)(1, 1), 1);
    // Forces that were asked for are a result.
    EXPECT_FALSE(atoms.unset("fx"));
    EXPECT_TRUE(atoms.unset("charge"));
    cuda::destroy(device);
}

TEST(Transfer, ToCudaKeepsVelocityAndMassAtIntegrationPrecision)
{
    cpu::Frame host = make_frame(3, 30.0);
    const double v[3] = {1.0 / 3.0, -2.0e-17 + 1.0e-3, 7.0 / 11.0};
    const double m[3] = {1.00794, 15.9994 + 1.0e-12, 12.011};
    for (int i = 0; i < 3; ++i)
    {
        host.span(kAtom_vy)[i] = v[i];
        host.span(kAtom_mass)[i] = m[i];
    }
    cuda::Frame d = cpu::to_cuda(host);
    std::vector<cuda::mixed_t> mass(3);
    ASSERT_EQ(cudaMemcpy(mass.data(), d.atoms.mass, 3 * sizeof(cuda::mixed_t), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int i = 0; i < 3; ++i)
        host.span(kAtom_vy)[i] = 0;
    cuda::to_cpu(d, host);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(host.span(kAtom_vy)[i], cuda::mixed_t(v[i]));
        EXPECT_EQ(mass[i], cuda::mixed_t(m[i]));
    }
    cuda::destroy(d);
}

TEST(Transfer, ToCudaFlattensTopologyIntoDeviceTables)
{
    cpu::Frame frame(4);
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    auto mass = frame.span(kAtom_mass);
    for (int i = 0; i < 4; ++i)
    {
        x[i] = 1.53 * i;
        y[i] = 0.0;
        z[i] = 0.0;
        mass[i] = 14.0;
    }
    frame.box = cpu::Box::cubic(20.0);

    // Per-atom topology (LAMMPS layout): the owner atom holds each
    // bond/angle/dihedral; cpu::to_cuda() re-flattens to device tables.
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_bond(0, 1, 0);
    frame.add_bond(1, 2, 0);
    frame.add_bond(2, 3, 0);
    frame.add_angle(0, 1, 2, 0);
    frame.add_angle(1, 2, 3, 0);
    frame.add_dihedral(0, 1, 2, 3, 0);

    auto d_frame = cpu::to_cuda(frame);

    EXPECT_NE(d_frame.bonds.atomi, nullptr);
    EXPECT_NE(d_frame.bonds.n_bonds, nullptr);
    EXPECT_NE(d_frame.angles.atomi, nullptr);
    EXPECT_NE(d_frame.angles.n_angles, nullptr);
    EXPECT_NE(d_frame.dihedrals.atomi, nullptr);
    EXPECT_NE(d_frame.dihedrals.n_dihedrals, nullptr);
    EXPECT_NE(d_frame.scalars, nullptr);

    cuda::destroy(d_frame);
}

TEST(Transfer, ToCudaRejectsDuplicateTagsDespiteCompleteIndex)
{
    cpu::Frame host(2);
    host.span(kAtom_tag)[0] = 10;
    host.span(kAtom_tag)[1] = 20;
    host.clear_tag_index();
    host.rebuild_tag_index(0, 2);
    host.span(kAtom_tag)[1] = host.span(kAtom_tag)[0];
    EXPECT_THROW(cpu::to_cuda(host), std::runtime_error);
}

TEST(Transfer, ToCudaPreservesImproperEndpointOrder)
{
    cpu::Frame host(4);
    const std::array<TagInt, 4> tags{80, 4, 91, 17};
    std::ranges::copy(tags, host.span(kAtom_tag).data());
    host.clear_tag_index();
    host.rebuild_tag_index(0, 4);
    host.add_improper(17, 4, 80, 91, 63);
    // The partner rows moved without rebuilding the host index.
    std::swap(host.span(kAtom_tag)[0], host.span(kAtom_tag)[3]);
    auto device = cpu::to_cuda(host);
    EXPECT_EQ(device.n_impropers(), 1);
    auto read = [](const int* column) {
        int value = -1;
        EXPECT_EQ(cudaMemcpy(&value, column, sizeof(value), cudaMemcpyDeviceToHost), cudaSuccess);
        return value;
    };
    EXPECT_EQ(read(device.impropers.atomi), 0);
    EXPECT_EQ(read(device.impropers.atomj), 1);
    EXPECT_EQ(read(device.impropers.atomk), 3);
    EXPECT_EQ(read(device.impropers.atoml), 2);
    EXPECT_EQ(read(device.impropers.type), 63);
    cuda::destroy(device);
}

TEST(Transfer, ThrowIfForceFaultReportsSccResidualAlone)
{
    auto host = make_frame(1, 10);
    auto device = cpu::to_cuda(host);
    cuda::ForceFault fault{};
    fault.kinds = cuda::ForceFault::kScc;
    fault.scc_status = -5;
    ASSERT_EQ(cudaMemcpy(device.force_fault, &fault, sizeof(fault), cudaMemcpyHostToDevice), cudaSuccess);
    try
    {
        cuda::throw_if_force_fault(device);
        ADD_FAILURE() << "Expected an SCC fault";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_STREQ(error.what(), "GFN1: invalid SCC residual");
    }
    cuda::destroy(device);
}
