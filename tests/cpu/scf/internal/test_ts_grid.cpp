#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "support/reference.h"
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
