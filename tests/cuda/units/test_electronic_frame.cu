/// @file tests/cuda/units/test_electronic_frame.cu
/// @brief Unit tests of `cuda::unit_boundary::ElectronicFrame`
///        (cuda/units/electronic_frame.cuh, electronic_frame.cu): after
///        `configure`, a `Scope` presents the parent device Frame in
///        electronic units, and `Scope::publish` converts the solver's energy,
///        stress, forces and charges back into the parent's own allocations.
///
/// Every physical run style is checked against an `electronic` reference
/// frame; the native solver result is written by a one-thread kernel.

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include "cuda/precision_helpers.h"

using namespace ATV;

namespace
{

// Columns are lattice vectors: a = (20,0,0), b = (3,18,0), c = (2,-1.5,16).
Mat3 tilted_cell()
{
    Mat3 cell = Mat3::diagonal(20.0, 18.0, 16.0);
    cell(0, 1) = 3.0;
    cell(0, 2) = 2.0;
    cell(1, 2) = -1.5;
    return cell;
}

/// Two opposite charges in a tilted cell, with non-zero image flags.
cpu::Frame charged_pair()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 1.0;
    f.span(kAtom_y)[0] = 0.5;
    f.span(kAtom_z)[0] = 0.25;
    f.span(kAtom_x)[1] = 3.0;
    f.span(kAtom_y)[1] = 1.0;
    f.span(kAtom_z)[1] = 2.0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = -0.5;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box(tilted_cell());
    // Atom 0 image (0, +1, -1); atom 1 image (2, 0, 0).
    f.span(kAtom_image)(0, 1) = static_cast<ATV::ImageInt>(1);
    f.span(kAtom_image)(0, 2) = static_cast<ATV::ImageInt>(-1);
    f.span(kAtom_image)(1, 0) = static_cast<ATV::ImageInt>(2);
    f.meta.get(kEnergy) = 0;
    f.meta.get(kStress).fill(0);
    return f;
}

/// A device Frame and Context built from one host Frame.
struct DeviceInput
{
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    explicit DeviceInput(const cpu::Frame& source) : frame(cpu::to_cuda(source))
    {
        ATV::cuda::geom_t cell[9];
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                cell[3 * i + j] = source.box.cell()(i, j);
        }
        context.host_box.assign_cell(cell);
    }
    ~DeviceInput() { ATV::cuda::destroy(frame); }
    DeviceInput(const DeviceInput&) = delete;
    DeviceInput& operator=(const DeviceInput&) = delete;
};

/// The native (electronic-unit) result of a solver: 3 eV, a 4 eV stress
/// component, 2 eV/Å on atom 0 and a -0.25 e charge on atom 0.
__global__ void native_solver_result(cuda::Frame frame)
{
    frame.scalars->energy = 3.;
    frame.scalars->stress[0] = 4.;
    cuda::encode_force(2., frame.atoms.fx[0]);
    frame.atoms.charge[0] = -.25;
}

constexpr const char* kRunStyles[] = {"metal", "real", "si", "cgs", "electron", "micro", "nano"};

} // namespace

TEST(ElectronicFrame, ScopePresentsParentInElectronicUnits)
{
    auto reference = charged_pair();
    units::annotate(reference, "electronic");
    for (const auto* style : kRunStyles)
    {
        SCOPED_TRACE(style);
        auto source = units::convert(reference, style);
        DeviceInput input(source);
        input.context.units = units::from_style(style);
        cuda::unit_boundary::ElectronicFrame adapter;
        adapter.configure(input.context, input.frame, true);
        cuda::unit_boundary::ElectronicFrame::Scope scope(adapter, input.context, input.frame);
        auto native = reference;
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        cuda::to_cpu(scope.frame(), native);
        EXPECT_NEAR(native.span(kAtom_x)[0], 1., 1.e-10);
        // Unit conversion rounds the uploaded charge and the converted charge.
        EXPECT_NEAR(native.span(kAtom_charge)[0], 1., atv_test::tolerance<cuda::force_t>(1.e-10, 2 * 1.0));
        EXPECT_NEAR(native.box.cell()(0, 0), 20., 1.e-10);
    }
}

TEST(ElectronicFrame, PublishConvertsResultsIntoParentAllocations)
{
    auto reference = charged_pair();
    units::annotate(reference, "electronic");
    for (const auto* style : kRunStyles)
    {
        SCOPED_TRACE(style);
        auto source = units::convert(reference, style);
        DeviceInput input(source);
        input.context.units = units::from_style(style);
        auto* const parent_force = input.frame.atoms.fx;
        cuda::unit_boundary::ElectronicFrame adapter;
        adapter.configure(input.context, input.frame, true);
        {
            cuda::unit_boundary::ElectronicFrame::Scope scope(adapter, input.context, input.frame);
            native_solver_result<<<1, 1>>>(scope.frame());
            scope.publish();
        }
        EXPECT_EQ(parent_force, input.frame.atoms.fx);
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        cuda::to_cpu(input.frame, source);
        auto result = units::convert(source, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), 3., 1.e-10);
        EXPECT_NEAR(result.meta.get(kStress)[0], 4., 1.e-10);
        // Converting back to electronic units propagates rounding at |q|=1/4.
        EXPECT_NEAR(result.span(kAtom_charge)[0], -.25, atv_test::tolerance<cuda::force_t>(1.e-10, 2 * .25));
        const auto u = units::PhysicalUnits::from_style(style);
        const auto e = units::PhysicalUnits::from_style("electronic");
        const double resolution = units::Conversion(u.force(), e.force())(cuda::kForceFixedResolution);
        EXPECT_NEAR(result.span(kAtom_fx)[0], 2., 2. * resolution + 1.e-9);
    }
}
