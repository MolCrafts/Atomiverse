/// @file tests/cpu/scf/basis_data/basis_table_helpers.h
/// @brief Shared checks for the static basis tables of
///        cpu/scf/basis_data/*.h: the l sequence and AO counts of one
///        `AtomBasis` row, and "rows Z = first..last are shipped".
#pragma once

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/basis_table.h"
#include "atomiverse/cpu/scf/cart.h"

namespace atv_test::basis_data {

using ATV::cpu::scf::basis_data::AtomBasis;

/// Angular momenta of the shells of one element, in table order.
inline std::vector<int> l_seq(const AtomBasis& ab) {
    std::vector<int> out;
    for (const auto& sh : ab.shells)
        out.push_back(sh.l);
    return out;
}

/// Cartesian AO count of one element: sum of (l+1)(l+2)/2.
inline int n_cart(const AtomBasis& ab) {
    int n = 0;
    for (const auto& sh : ab.shells)
        n += ATV::cpu::scf::n_cart_of(sh.l);
    return n;
}

/// Spherical AO count of one element: sum of 2l+1.
inline int n_sph(const AtomBasis& ab) {
    int n = 0;
    for (const auto& sh : ab.shells)
        n += 2 * sh.l + 1;
    return n;
}

/// Every row Z = z_first..z_last of `table` carries at least one shell.
inline void expect_rows_non_empty(const std::vector<AtomBasis>& table,
                                  int z_first, int z_last) {
    ASSERT_GT(table.size(), static_cast<std::size_t>(z_last));
    for (int z = z_first; z <= z_last; ++z)
        EXPECT_FALSE(table[static_cast<std::size_t>(z)].shells.empty()) << z;
}

} // namespace atv_test::basis_data
