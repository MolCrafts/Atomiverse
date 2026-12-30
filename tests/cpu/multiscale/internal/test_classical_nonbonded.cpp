/// @file tests/cpu/multiscale/internal/test_classical_nonbonded.cpp
/// @brief Unit tests of `cpu::multiscale::internal::ClassicalNonbonded`
///        (cpu/multiscale/internal/classical_nonbonded.h): the ONIOM
///        low-level LJ and Coulomb of the whole system and of its model
///        region, against direct sums.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/internal/classical_nonbonded.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"

using namespace ATV;
using cpu::multiscale::internal::ClassicalNonbonded;

namespace
{

ClassicalNonbonded::Energies launch(const ClassicalNonbonded& low, cpu::Frame& f, const std::vector<int>& model,
                                    bool forces)
{
    ATV::test::ListedFrame fixture(f, low.cutoff());
    std::vector<int> mask(f.nlocal());
    for (int i : model)
        mask[i] = 1;
    return low.launch({fixture.context, f, 0, 0}, mask, forces);
}

} // namespace

TEST(ClassicalNonbonded, LaunchReturnsShiftedLjForTwoAtoms)
{
    const double eps = 0.01;
    const double sigma = 3.4;
    const double cutoff = 10.0;
    const double r = 5.0;
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(40);
    const auto e = launch(ClassicalNonbonded{{{1, 1, eps, sigma}}, cutoff}, f, {}, false);
    const double s6 = std::pow(sigma / r, 6.0);
    const double s6c = std::pow(sigma / cutoff, 6.0);
    const double e_expect = 4.0 * eps * (s6 * s6 - s6) - 4.0 * eps * (s6c * s6c - s6c);
    EXPECT_NEAR(e.real, e_expect, 1e-12);
    EXPECT_EQ(e.model, 0);
}

/// Both energies and the forces of their difference against the direct sum over
/// nearest images, in cells wider and narrower than twice the cutoff.
TEST(ClassicalNonbonded, LaunchMatchesDirectSumOverNearestImages)
{
    constexpr int n = 40;
    const std::vector<int> model{17, 3, 30, 4, 5};
    for (const double edge : {20., 11.})
    {
        SCOPED_TRACE(edge);
        cpu::Frame f(n);
        Mat3 cell = Mat3::diagonal(edge, edge, edge);
        cell(0, 1) = 0.2 * edge;
        f.box = cpu::Box(cell);
        std::vector<Vec3> x(n);
        std::vector<double> q(n);
        for (int i = 0; i < n; ++i)
        {
            const int layer = i / 16;
            const double e = 0.02 * std::sin(12.9 * i);
            x[i] = f.box.to_cartesian({(i % 4) / 4. + e, (i / 4 % 4) / 4. - e, layer / 3. + e});
            q[i] = 0.3 * std::cos(3.1 * i);
            f.span(kAtom_x)[i] = x[i][0];
            f.span(kAtom_y)[i] = x[i][1];
            f.span(kAtom_z)[i] = x[i][2];
            f.span(kAtom_charge)[i] = q[i];
            f.span(kAtom_type)[i] = 1;
            f.span(kAtom_tag)[i] = i + 1;
        }
        const double rc = 7;
        const auto e = launch(ClassicalNonbonded{{{1, 1, 0.5, 2}}, rc, true}, f, model, true);
        const double k = cpu::Context{}.units.coulomb_constant();
        const double c6 = std::pow(2 / rc, 6);
        double real = 0;
        double region = 0;
        std::vector<Vec3> force(n);
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < i; ++j)
            {
                Vec3 d = x[i] - x[j];
                f.box.min_image(d[0], d[1], d[2]);
                const double r = d.norm();
                if (r >= rc)
                    continue;
                const double s6 = std::pow(2 / r, 6);
                const double energy = 2 * (s6 * s6 - s6 - c6 * c6 + c6) + k * q[i] * q[j] / r;
                real += energy;
                if (std::ranges::count(model, i) && std::ranges::count(model, j))
                {
                    region += energy;
                    continue;
                }
                const Vec3 pair = d * ((12 * (2 * s6 * s6 - s6) + k * q[i] * q[j] / r) / (r * r));
                force[i] = force[i] + pair;
                force[j] = force[j] - pair;
            }
        }
        EXPECT_NE(region, 0);
        EXPECT_NEAR(e.real, real, 1e-11);
        EXPECT_NEAR(e.model, region, 1e-12);
        for (int i = 0; i < n; ++i)
        {
            EXPECT_NEAR(f.span(kAtom_fx)[i], force[i][0], 1e-11);
            EXPECT_NEAR(f.span(kAtom_fy)[i], force[i][1], 1e-11);
            EXPECT_NEAR(f.span(kAtom_fz)[i], force[i][2], 1e-11);
        }
    }
}

TEST(ClassicalNonbonded, LaunchRejectsMissingList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    const ClassicalNonbonded low{{{1, 1, 0.1, 1}}, 5};
    EXPECT_THROW(low.launch({ctx, f, 0, 0}, {}, false), std::runtime_error);
}

TEST(ClassicalNonbonded, LaunchRejectsUndefinedPair)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = 2;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    EXPECT_THROW(launch(ClassicalNonbonded{{{1, 1, 0.1, 1}}, 5}, f, {}, false), std::invalid_argument);
}

TEST(ClassicalNonbonded, LaunchRejectsOnlyInteractingCoincidentSites)
{
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 1;
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = -1;
    const ClassicalNonbonded lj{{{1, 1, 0.1, 1}}, 5};
    const ClassicalNonbonded coul{{{1, 1, 0, 1}}, 5, true};
    const ClassicalNonbonded inactive{{{1, 1, 0, 1}}, 5};
    EXPECT_THROW(launch(lj, f, {}, false), std::invalid_argument);
    EXPECT_THROW(launch(coul, f, {}, true), std::invalid_argument);
    EXPECT_EQ(launch(inactive, f, {}, true).real, 0);
    f.span(kAtom_charge)[1] = 0;
    EXPECT_EQ(launch(coul, f, {}, false).real, 0);
}

TEST(ClassicalNonbonded, LaunchMatchesPeriodicRealModelAndDifference)
{
    // OpenMM 8.6.1.dev-b399af4 Reference State energy and forces (eV, eV/A).
    // CutoffPeriodic, dielectric 1, no switch, tail or exceptions (even O-C).
    // Scale charges to metal K and add Kqiqj/rc - LJ(rc) per included pair.
    const Vec3 xyz[] = {{.69, .76, .46},    {15.85, .4, .12}, {13.1, 3.43, 17.65},
                        {4.65, 15.45, 1.8}, {16.7, 16.4, .8}, {6., 4., 2.}};
    const double charge[] = {.24, -.41, .19, -.15, .09, .04};
    const Vec3 real[] = {{-1.1067440034589648, -0.6630094502339239, -0.42397535905129685},
                         {0.8285456202471079, 1.0551952398219795, 0.28702387048526634},
                         {0.22541600323263372, -0.40314115915542686, 0.13739191524871025},
                         {0.007113102643948235, 0.01324985518814858, 0.004810875697796086},
                         {0.045669277335274705, -0.0022944856207772484, -0.0052513023804758125},
                         {0, 0, 0}};
    const Vec3 model[] = {{-1.3042759099999202, -0.5589753899999653, -0.5279212016666339},
                          {1.3042759099999202, 0.5589753899999653, 0.5279212016666339}};
    const ClassicalNonbonded low{
        {{1, 1, .006, .68}, {2, 2, .011, .92}, {3, 3, .009, 1.12}, {4, 4, .014, 1.45}}, 5.5, true};
    Mat3 cell = Mat3::diagonal(16, 17, 18);
    cell(0, 1) = 3;
    cell(0, 2) = -2;
    cell(1, 2) = 2;
    constexpr double er = -2.0187962751743926;
    constexpr double es = -1.4600106023998118;
    constexpr int mask[] = {1, 1, 0, 0, 0, 0};
    for (int n : {2, 6})
    {
        cpu::Frame f(n);
        f.box = cpu::Box(cell);
        for (int i = 0; i < n; ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = std::min(4, i + 1);
            f.span(kAtom_charge)[i] = charge[i];
            f.span(kAtom_x)[i] = xyz[i][0];
            f.span(kAtom_y)[i] = xyz[i][1];
            f.span(kAtom_z)[i] = xyz[i][2];
        }
        test::ListedFrame fixture(f, 5.5);
        fixture.context.units = units::from_style("metal");
        const cpu::LaunchContext ctx{fixture.context, f, 0, 0};
        for (bool subtract : {false, true})
        {
            if (subtract && n == 2)
                continue;
            const auto energy = low.launch(ctx, subtract ? std::span<const int>(mask) : std::span<const int>{}, true);
            const double expected = n == 2 ? es : er;
            EXPECT_NEAR(energy.real, expected, 1e-8 * std::abs(expected));
            EXPECT_NEAR(energy.model, subtract ? es : 0., subtract ? 1e-8 * std::abs(es) : 0.);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                for (int i = 0; i < n; ++i)
                {
                    const double force = (n == 2 ? model : real)[i][axis] - (subtract && i < 2 ? model[i][axis] : 0.);
                    EXPECT_NEAR(f.span(key)[i], force, force == 0 ? 1e-14 : 1e-8 * std::abs(force));
                    f.span(key)[i] = 0;
                }
                ++axis;
            }
        }
    }
}
