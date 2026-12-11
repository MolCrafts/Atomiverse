/// @file tests/core/test_quantity.cpp
/// @brief Unit tests of core/quantity.h: `Quantity` algebra
///        (`operator*`, `numerical_value_in` with its dimension / domain
///        checks) and the static-unit free function `convert<From, To>`.
///        Units come from `UnitContext` (core/physical_units.h).
#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/physical_units.h"
#include "atomiverse/core/quantity.h"

using namespace ATV;

TEST(Quantity, OperatorTimesCombinesValuesAndDimensions) {
    constexpr auto u = units::UnitContext::from_style("real");
    constexpr auto charge = u.quantity(2., u.charge());
    constexpr auto field = u.quantity(.03, u.electric_field());
    constexpr auto f = charge * field;
    static_assert(f.unit.dimension == u.force().dimension);
    EXPECT_NEAR(f.numerical_value_in(u.force()), 1.3836328698371416, 1e-14);
    constexpr auto metal = units::UnitContext::from_style("metal");
    EXPECT_NEAR(f.numerical_value_in(metal.force()), .06, 1e-14);
    EXPECT_NEAR((f * u.quantity(3., u.length())).numerical_value_in(u.energy()),
                4.150898609511425, 1e-13);
}

TEST(Quantity, NumericalValueInRejectsOtherDimensionOrDomain) {
    constexpr auto u = units::UnitContext::from_style("real");
    constexpr auto f =
        u.quantity(2., u.charge()) * u.quantity(.03, u.electric_field());
    EXPECT_THROW(f.numerical_value_in(u.length()), std::invalid_argument);
    const units::Unit reduced_force{u.force().dimension, 1., 1};
    EXPECT_THROW(f.numerical_value_in(reduced_force), std::invalid_argument);
}

TEST(Quantity, ConvertBetweenStaticUnitsIsCheckedAtCompileTime) {
    constexpr auto real = units::UnitContext::from_style(units::Style::real);
    constexpr auto metal = units::UnitContext::from_style(units::Style::metal);
    constexpr auto source = real.energy();
    constexpr auto target = metal.energy();
    static_assert(noexcept(units::convert<source, target>(1.)));
    static_assert(units::convert<target, target>(.03) == .03);
    static_assert(units::convert<source, target>(1.)
                  == units::convert(1., source, target));
    volatile double kcal_per_mol = 23.060547830619;
    EXPECT_NEAR((units::convert<source, target>(kcal_per_mol)), 1., 1e-12);
}
