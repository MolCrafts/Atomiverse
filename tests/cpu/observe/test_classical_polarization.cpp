/// @file tests/cpu/observe/test_classical_polarization.cpp
/// @brief Unit tests of `cpu::md::ClassicalPolarization`
///        (cpu/observe/classical_polarization.h).

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/classical_polarization.h"

using namespace ATV;

TEST(ClassicalPolarization, LaunchComputesDipoleAndPolarizationOverVolume)
{
    // Two opposite charges on z-axis → P_z = (q z_+ + (-q) z_-)/V
    constexpr double q = 1.0;
    constexpr double z_p = 12.0;
    constexpr double z_m = 8.0;
    constexpr double L = 20.0;
    const double V = L * L * L;
    const double Pz_pin = (q * z_p + (-q) * z_m) / V;

    cpu::Frame f(2);
    f.span(kAtom_x)[0] = f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[0] = f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = z_p;
    f.span(kAtom_z)[1] = z_m;
    f.span(kAtom_charge)[0] = q;
    f.span(kAtom_charge)[1] = -q;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 1;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(L);

    cpu::md::ClassicalPolarization pol;
    cpu::Context ctx;
    pol.launch({ctx, f, /*stage=*/0, /*step=*/0});

    EXPECT_NEAR(pol.Pz(), Pz_pin, 1e-14);
    EXPECT_NEAR(pol.Px(), 0.0, 1e-14);
    EXPECT_NEAR(pol.Py(), 0.0, 1e-14);
    EXPECT_NEAR(pol.dipole()[2], q * z_p - q * z_m, 1e-14);
}

TEST(ClassicalPolarization, LaunchUnwrapsEachAxisAndIgnoresNeutralRows)
{
    cpu::Frame f(3);
    f.box = cpu::Box::orthorhombic(8, 10, 12);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_charge)[i] = 1 - i;
        f.span(kAtom_x)[i] = 2;
        f.span(kAtom_y)[i] = 3;
        f.span(kAtom_z)[i] = 4;
        for (int d = 0; d < 3; ++d)
            f.span(kAtom_image)(i, d) = 0;
    }
    f.span(kAtom_image)(0, 0) = -2;
    f.span(kAtom_image)(0, 1) = 1;
    f.span(kAtom_image)(1, 1) = 5;
    f.span(kAtom_image)(2, 2) = -1;
    cpu::md::ClassicalPolarization pol;
    cpu::Context ctx;
    pol.launch({ctx, f, 0, 0});
    constexpr double moment[] = {-16, 10, 12};
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_EQ(pol.dipole()[d], moment[d]);
        EXPECT_DOUBLE_EQ(pol.P()[d], moment[d] / 960);
    }
}

TEST(ClassicalPolarization, LaunchRejectsInvalidCell)
{
    cpu::Frame f(1);
    cpu::md::ClassicalPolarization pol;
    cpu::Context ctx;
    EXPECT_THROW(pol.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(ClassicalPolarization, LaunchUsesFullCellForSignedImages)
{
    cpu::Frame f(1);
    auto cell = Mat3::diagonal(8, 10, 12);
    cell(0, 1) = 2;
    cell(0, 2) = -1;
    cell(1, 2) = 2;
    f.box.set_cell(cell);
    f.span(kAtom_charge)[0] = -1;
    f.span(kAtom_x)[0] = 4.5;
    f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 6;
    f.span(kAtom_image)(0, 0) = f.span(kAtom_image)(0, 2) = -1;
    f.span(kAtom_image)(0, 1) = 1;
    cpu::md::ClassicalPolarization pol;
    cpu::Context ctx;
    pol.launch({ctx, f, 0, 0});
    constexpr double moment[] = {0.5, -14, 6};
    for (int d = 0; d < 3; ++d)
    {
        EXPECT_EQ(pol.dipole()[d], moment[d]);
        EXPECT_DOUBLE_EQ(pol.P()[d], moment[d] / 960);
    }
}
