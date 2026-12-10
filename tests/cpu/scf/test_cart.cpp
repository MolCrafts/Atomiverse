/// @file tests/cpu/scf/test_cart.cpp
/// @brief Unit tests of the free functions of cpu/scf/cart.h: the Cartesian
///        component count `n_cart_of` and the libcint enumeration order
///        `fill_cart_comps` (the device `cart_ang_device(L)` must follow it).

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/cart.h"

TEST(Cart, NCartOfCountsDAndFComponents) {
    EXPECT_EQ(ATV::cpu::scf::n_cart_of(2), 6);
    EXPECT_EQ(ATV::cpu::scf::n_cart_of(3), 10);
}

// Device cart_ang_device(L) must follow fill_cart_comps.
TEST(Cart, FillCartCompsEnumeratesDAndFInLibcintOrder) {
    int d[6][3];
    ATV::cpu::scf::fill_cart_comps(2, d);
    EXPECT_EQ(d[0][0], 2);
    EXPECT_EQ(d[0][1], 0);
    EXPECT_EQ(d[0][2], 0);
    EXPECT_EQ(d[5][0], 0);
    EXPECT_EQ(d[5][1], 0);
    EXPECT_EQ(d[5][2], 2);

    int f[10][3];
    ATV::cpu::scf::fill_cart_comps(3, f);
    EXPECT_EQ(f[0][0], 3);
    EXPECT_EQ(f[4][0], 1);
    EXPECT_EQ(f[4][1], 1);
    EXPECT_EQ(f[4][2], 1);
    EXPECT_EQ(f[9][2], 3);
}
