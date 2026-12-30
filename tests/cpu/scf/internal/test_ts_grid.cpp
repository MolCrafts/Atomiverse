#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "support/reference.h"
#include <array>
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;
using namespace ATV::cpu::scf;
TEST(TsGrid, VolumesNormalizeTheStockholderAndScaleWithDensity)
{
    // A lone centre has unit stockholder weight. For rho = exp(-r²)
    // its third radial moment is 4 pi integral r^5 exp(-r²) dr = 4 pi.
    cpu::Frame single(1);
    single.span(kAtom_atomic_number)[0] = 1;
    internal::IntegralWorkspace one(single, BasisSet::STO3G, -1);
    const double alpha = .5;
    const double coeff = 1.;
    one.shells[0] = {1, &alpha, &coeff, {0, 0, 0}, 0, 0};
    RealMatrix unit = xt::ones<double>({1, 1});
    const auto isolated = internal::TsGrid(one, unit).volumes();
    EXPECT_NEAR(isolated[0] * internal::NeutralAtom(1).moment, 4 * std::numbers::pi, 1e-7);

    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_z)[1] = .8;
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    RealMatrix p = {{1., .3}, {.3, 1.}};
    internal::TsGrid grid(ints, p);
    auto v = grid.volumes();
    EXPECT_GT(v[0], 0);
    EXPECT_NEAR(v[0], v[1], 1e-12);
    p *= 2;
    EXPECT_NEAR(grid.volumes()[0], 2 * v[0], 1e-12);
    p *= 0;
    EXPECT_THROW(static_cast<void>(grid.volumes()), std::runtime_error);
}

TEST(TsGrid, VolumesMatchFrozenMolecularDensities)
{
    // molecular_ts.npy from b8e7e3a61c cases: neutral singlets in Bohr, signed level-3
    // grid and HORTON 2.3.5 neutral proatoms. Freeze PySCF 2.15.1 RHF/STO-3G
    // make_rdm1() for each geometry (conv_tol=1e-13, conv_tol_grad=1e-12).
    const auto [dimer, methanol, shifted] =
        atv_test::Reference::load<std::array<RealMatrix, 3>>("molecular_ts_density");
    struct Site
    {
        int number;
        double x, y, z, volume;
    };
    const auto check = [](const RealMatrix& density, const std::array<Site, 6>& sites) {
        cpu::Frame frame(6);
        for (int i = 0; i < 6; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = sites[i].number;
            frame.span(kAtom_x)[i] = sites[i].x * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = sites[i].y * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = sites[i].z * units::kBohrInAngstrom;
        }
        internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
        const auto volumes = internal::TsGrid(ints, density).volumes();
        ASSERT_EQ(volumes.size(), sites.size());
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(volumes[i], sites[i].volume, 1e-7);
    };
    check(dimer, {{{8, 0.1, 0.3, -0.4, 0.28265308500306546},
                   {1, 1.82, 0.58, 0.03, 0.38946966823297374},
                   {1, -0.58, 1.96, -0.86, 0.3441629368290025},
                   {8, 5.55, 0.7, 0.61, 0.2922539507483422},
                   {1, 6.83, 1.4, -0.43, 0.3461855238434414},
                   {1, 5.62, -1.09, 0.21, 0.35742896727404533}}});
    check(methanol, {{{6, 0.02, 0.18, 0.1, 0.47397450347728043},
                      {8, 2.61, 0.53, 0.48, 0.3440433974540565},
                      {1, -0.84, 1.89, -0.25, 0.5167139473408783},
                      {1, -0.38, -1.16, -1.51, 0.5137384854165117},
                      {1, -0.93, -0.36, 1.84, 0.5174034419288053},
                      {1, 3.38, -1.1, 0.72, 0.395681234221463}}});
    check(shifted, {{{8, 0.1, 0.3, -0.4, 0.28316536101392237},
                     {1, 1.82, 0.58, 0.03, 0.3949886989428597},
                     {1, -0.58, 1.96, -0.86, 0.3448835523398346},
                     {8, 5.32, 0.56, 0.68, 0.2974535319931788},
                     {1, 6.83, 1.4, -0.43, 0.35516275453621676},
                     {1, 5.62, -1.09, 0.21, 0.3615806317811927}}});
}

TEST(TsGrid, ReverseContractsMovingGridAndDensityResponse)
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_z)[1] = .8;
    RealMatrix p = {{1., .3}, {.3, .7}};
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    const double lambda[] = {.6, -.2};
    RealMatrix grad = xt::zeros<double>({2, 3});
    auto potential = internal::TsGrid(ints, p).reverse(lambda, grad);
    auto displaced = [&](double step) {
        f.span(kAtom_z)[1] = .8 + units::convert(step, units::Length::Bohr, units::Length::Angstrom);
        internal::IntegralWorkspace shifted(f, BasisSet::STO3G);
        p(0, 0) = 1 + step;
        auto v = internal::TsGrid(shifted, p).volumes();
        return lambda[0] * v[0] + lambda[1] * v[1];
    };
    double h = 1e-5;
    EXPECT_NEAR(grad(0, 2) + grad(1, 2), 0, 1e-12);
    EXPECT_NEAR(grad(1, 2) + potential(0, 0), (displaced(h) - displaced(-h)) / (2 * h), 1e-8);
}

namespace
{
// Two distorted (OHH)3 singlets, positions in Bohr. PySCF 2.15.1 spherical
// RHF/STO-3G (1e-11 Ha, orbital residual 1e-9), signed level-3 grid and
// HORTON fine neutral proatoms. libMBD 0.16.0 rsscs (beta=.83, a=6, 15 nodes)
// supplies the fixed force and dE/dv from the alpha, C6 and radius gradients.
// Central differences at 1e-3 and 5e-4 Bohr hold v fixed or recompute RHF,
// grid and v at each displacement. All energies and forces in Ha and Ha/Bohr.
struct Trimer
{
    using Coordinates = std::array<std::array<double, 3>, 9>;
    Coordinates xyz;
    std::array<double, 9> volume;
    double rhf, energy;
    Coordinates fixed;
    std::array<double, 9> adjoint;
    std::array<Coordinates, 2> fixed_fd, relaxed, total;
    std::array<std::array<double, 21>, 21> coefficients;
    std::array<double, 21> orbital_energies;

    void read(atv_test::Reference& in)
    {
        in(xyz, volume, rhf, energy, fixed, adjoint, fixed_fd, relaxed, total, coefficients, orbital_energies);
    }
};
} // namespace

TEST(TsGrid, AddRhfResponseRelaxesMbdForces)
{
    constexpr double tolerance = 2e-6;
    for (const auto& pin : atv_test::Reference::load<std::array<Trimer, 2>>("molecular_mbd_forces"))
    {
        cpu::Frame frame(9);
        RealMatrix gradient = xt::zeros<double>({9, 3});
        for (int i = 0; i < 9; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
            frame.span(kAtom_x)[i] = pin.xyz[i][0] * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = pin.xyz[i][1] * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = pin.xyz[i][2] * units::kBohrInAngstrom;
            for (int d = 0; d < 3; ++d)
                gradient(i, d) = -pin.fixed[i][d];
        }

        internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
        RealMatrix coefficients = xt::empty<double>({21, 21});
        RealVector energies = xt::empty<double>({21});
        RealVector occupation = xt::zeros<double>({21});
        for (int i = 0; i < 21; ++i)
        {
            energies(i) = pin.orbital_energies[i];
            occupation(i) = i < 15 ? 1.0 : 0.0;
            for (int j = 0; j < 21; ++j)
                coefficients(i, j) = pin.coefficients[i][j];
        }
        const SlaterDeterminant det(coefficients, energies, occupation, 15);
        const auto density = det.density_total();
        const internal::TsGrid grid(ints, density);
        grid.add_rhf_response(det, pin.adjoint, gradient);
        for (const auto& forces : pin.relaxed)
        {
            double frozen_error = 0;
            for (int i = 0; i < 9; ++i)
            {
                for (int d = 0; d < 3; ++d)
                {
                    EXPECT_NEAR(-gradient(i, d), forces[i][d], tolerance);
                    frozen_error = std::max(frozen_error, std::abs(pin.fixed[i][d] - forces[i][d]));
                }
            }
            EXPECT_GT(frozen_error, tolerance);
        }
    }
}
