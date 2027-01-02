/// @file tests/cpu/semiempirical/test_dftb2_onsite_gamma.cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <array>
#include <gtest/gtest.h>
#include <vector>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

// DFTB+ 26.1, mio-1-1, O:p H:s, Gamma, 0 K, neutral restricted water.
// Atomic SCC and Ewald tolerances 1e-11, 300 iterations, OnSiteCorrection
// Ouu, Oud, Huu, Hud in Ha as below. Positions and cell in Angstrom times
// 1.8897261245650618 Bohr/Angstrom. Convert results.tag extrapolated0_energy,
// gross_atomic_charges, forces and stress with 27.211386245988 eV/Ha.
// Translating H by the third lattice vector changed forces by <3e-11 eV/Å.
TEST(DFTB2, CalcStressWithOnsiteCorrectionInSkewGammaCell)
{
    auto cell = Mat3::diagonal(5.1, 5.45, 5.8);
    cell(0, 1) = .77;
    cell(0, 2) = -.36;
    cell(1, 2) = .53;
    constexpr double xyz[][3] = {{1.64, 1.71, 1.5}, {2.41, 1.77, 2.07}, {.90, 1.62, 2.11}};
    const std::vector<DftbOnsiteIntegral> rows{{1, {0}, {0}},
                                               {8, {0, .08672, .08672, -.00523}, {0, .14969, .14969, .03834}}};
    constexpr double charges[] = {-0.67200651049050, 0.33641840937255, 0.33558810111795};
    constexpr double forces[][3] = {{-0.14293172195470, -0.02565726050559, 0.30957858458668},
                                    {0.66402431359965, 0.08003487798447, -0.11362677929956},
                                    {-0.52109259164495, -0.05437761747888, -0.19595180528712}};
    constexpr double stress[] = {6.62622973554673e-3, 5.45203116982839e-4,  3.95200929728787e-4,
                                 5.45203062273048e-4, -1.34030024856130e-4, 3.13975554741056e-5,
                                 3.95200896055262e-4, 3.13975472757581e-5,  -1.79920588047514e-3};
    constexpr int voigt[] = {0, 3, 4, 3, 1, 5, 4, 5, 2};

    cpu::Frame frame(3);
    frame.box.set_cell(cell);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice};
    method.set_convergence(1e-11);
    method.set_max_iter(300);
    method.set_ewald(10., 1e-11);
    for (bool translated : {false, true})
    {
        SCOPED_TRACE(translated);
        for (int a = 0; a < 3; ++a)
        {
            frame.span(kAtom_atomic_number)[a] = a == 0 ? 8 : 1;
            const auto axes = std::array{kAtom_x, kAtom_y, kAtom_z};
            for (int k = 0; k < 3; ++k)
                frame.span(axes[k])[a] = xyz[a][k] + (translated && a == 1 ? cell(k, 2) : 0.);
        }
        method.set_onsite_correction(std::nullopt);
        method.calc_energy(frame);
        const auto off = method.last_energy();
        method.set_onsite_correction(rows);
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), -110.24378144383643, 1e-5);
        EXPECT_NEAR(method.last_energy() - off, 0.7222305086354055, 1e-5);
        EXPECT_LE(method.last_scc_residual(), method.tol());
        for (int a = 0; a < 3; ++a)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[a], charges[a], 1e-5);
            EXPECT_NEAR(frame.span(kAtom_fx)[a], forces[a][0], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fy)[a], forces[a][1], 1e-4);
            EXPECT_NEAR(frame.span(kAtom_fz)[a], forces[a][2], 1e-4);
        }
        const auto tensor = method.calc_stress(frame);
        for (std::size_t i = 0; i < std::size(stress); ++i)
            EXPECT_NEAR(tensor[voigt[i]], stress[i], 1e-5) << i;
    }
}
} // namespace
