#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;
using namespace ATV::cpu::scf;
TEST(TsGrid, VolumesNormalizeTheStockholderAndScaleWithDensity) {
    // A lone centre has unit stockholder weight. For rho = exp(-r²)
    // its third radial moment is 4 pi integral r^5 exp(-r²) dr = 4 pi.
    cpu::Frame single(1);
    single.span(kAtom_atomic_number)[0] = 1;
    internal::IntegralWorkspace one(single, BasisSet::STO3G, -1);
    const double alpha = .5, coeff = 1.;
    one.shells[0] = {1, &alpha, &coeff, {0, 0, 0}, 0, 0};
    RealMatrix unit = xt::ones<double>({1, 1});
    const auto isolated = internal::TsGrid(one, unit).volumes();
    EXPECT_NEAR(isolated[0] * internal::NeutralAtom(1).moment,
                4 * std::numbers::pi, 1e-7);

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
    EXPECT_THROW(grid.volumes(), std::runtime_error);
}
TEST(TsGrid, ReverseContractsMovingGridAndDensityResponse) {
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_z)[1] = .8;
    RealMatrix p = {{1., .3}, {.3, .7}};
    internal::IntegralWorkspace ints(f, BasisSet::STO3G);
    const double lambda[] = {.6, -.2};
    RealMatrix grad = xt::zeros<double>({2, 3});
    auto potential = internal::TsGrid(ints, p).reverse(lambda, grad);
    auto displaced = [&](double step) {
        f.span(kAtom_z)[1] = .8
                             + units::convert(step, units::Length::Bohr,
                                              units::Length::Angstrom);
        internal::IntegralWorkspace shifted(f, BasisSet::STO3G);
        p(0, 0) = 1 + step;
        auto v = internal::TsGrid(shifted, p).volumes();
        return lambda[0] * v[0] + lambda[1] * v[1];
    };
    double h = 1e-5;
    EXPECT_NEAR(grad(0, 2) + grad(1, 2), 0, 1e-12);
    EXPECT_NEAR(grad(1, 2) + potential(0, 0),
                (displaced(h) - displaced(-h)) / (2 * h), 1e-8);
}
