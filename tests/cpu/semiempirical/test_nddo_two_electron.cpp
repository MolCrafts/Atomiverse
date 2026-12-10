/// @file tests/cpu/semiempirical/test_nddo_two_electron.cpp
/// @brief Unit tests of cpu/semiempirical/nddo_two_electron.h: the active
///        region and validation of `build_two_center_integral_block` and the
///        bounds check of `NDDOTwoCenterIntegralBlock::at`.
#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include "atomiverse/cpu/semiempirical/nddo_two_electron.h"
#include "atomiverse/semiempirical/nddo_parameters.h"

using namespace ATV::cpu::semiempirical;

namespace {

/// Dense p/p, s/s, and both rectangular orientations, alternating polar and
/// generic geometries, for AM1 and RM1. `fn(pair, pi, pj, x, y, z)` runs under
/// a SCOPED_TRACE naming the case.
template <class Fn>
void for_each_block_case(Fn&& fn) {
    for (const auto method : {ATV::semiempirical::SemiEmpiricalMethod::AM1,
                              ATV::semiempirical::SemiEmpiricalMethod::RM1}) {
        int step = 0;
        for (const auto elements : {std::array<int, 2>{6, 6},
                                    {1, 1},
                                    {6, 1},
                                    {1, 6},
                                    {6, 6},
                                    {1, 1},
                                    {6, 6}}) {
            SCOPED_TRACE(::testing::Message()
                         << "method=" << int(method) << " step=" << step);
            const auto* pi =
                ATV::semiempirical::nddo_parameter(method, elements[0]);
            const auto* pj =
                ATV::semiempirical::nddo_parameter(method, elements[1]);
            NDDOSystem pair;
            pair.method = method;
            pair.atoms = {{elements[0], 0, pi->n_orbitals - 1, pi->n_orbitals,
                           pi->core_charge, pi},
                          {elements[1], pi->n_orbitals,
                           pi->n_orbitals + pj->n_orbitals - 1, pj->n_orbitals,
                           pj->core_charge, pj}};
            pair.n_orbitals = pi->n_orbitals + pj->n_orbitals;
            const bool polar = (++step % 2 == 1);
            std::array<ATV::StorageReal, 2> x{0, polar ? 0.0 : 0.73};
            std::array<ATV::StorageReal, 2> y{0, polar ? 0.0 : -0.38};
            std::array<ATV::StorageReal, 2> z{0, polar ? 1.43 : 1.17};
            fn(pair, *pi, *pj, x, y, z);
        }
    }
}

} // namespace

TEST(NddoTwoElectron,
     BuildTwoCenterIntegralBlockReusesActiveRegionAcrossPairSizes) {
    // One reused block per method; within a method the pair sizes change
    // the active count and row stride, polar axes give exact zeros.
    NDDOTwoCenterIntegralBlock reused;
    ATV::semiempirical::SemiEmpiricalMethod current{};
    bool first = true;
    for_each_block_case([&](const NDDOSystem& pair,
                            const ATV::semiempirical::AM1Parameter& pi,
                            const ATV::semiempirical::AM1Parameter& pj,
                            std::array<ATV::StorageReal, 2>& x,
                            std::array<ATV::StorageReal, 2>& y,
                            std::array<ATV::StorageReal, 2>& z) {
        if (first || pair.method != current) {
            reused = NDDOTwoCenterIntegralBlock{};
            reused.values.fill(731.0);
            current = pair.method;
            first = false;
        }
        const auto before = reused.values;
        NDDOTwoCenterIntegralBlock fresh;
        build_two_center_integral_block(pair, x.data(), y.data(), z.data(), 0,
                                        1, fresh);
        build_two_center_integral_block(pair, x.data(), y.data(), z.data(), 0,
                                        1, reused);
        ASSERT_EQ(reused.atom_i, 0);
        ASSERT_EQ(reused.atom_j, 1);
        ASSERT_EQ(reused.n_pairs_i, pi.n_orbitals * (pi.n_orbitals + 1) / 2);
        ASSERT_EQ(reused.n_pairs_j, pj.n_orbitals * (pj.n_orbitals + 1) / 2);
        const int active = reused.n_pairs_i * reused.n_pairs_j;
        for (int k = 0; k < active; ++k)
            EXPECT_DOUBLE_EQ(reused.values[k], fresh.values[k])
                << "entry=" << k;
        for (int k = active; k < 100; ++k)
            EXPECT_DOUBLE_EQ(reused.values[k], before[k]) << "inactive=" << k;
    });
}

TEST(NDDOTwoCenterIntegralBlock, AtRejectsIndexOutsideActiveRegion) {
    for_each_block_case([](const NDDOSystem& pair,
                           const ATV::semiempirical::AM1Parameter&,
                           const ATV::semiempirical::AM1Parameter&,
                           std::array<ATV::StorageReal, 2>& x,
                           std::array<ATV::StorageReal, 2>& y,
                           std::array<ATV::StorageReal, 2>& z) {
        NDDOTwoCenterIntegralBlock block;
        build_two_center_integral_block(pair, x.data(), y.data(), z.data(), 0,
                                        1, block);
        EXPECT_THROW(block.at(block.n_pairs_i, 0), std::runtime_error);
        EXPECT_THROW(block.at(0, block.n_pairs_j), std::runtime_error);
    });
}

TEST(NddoTwoElectron, BuildTwoCenterIntegralBlockRejectsPairOutsideSpCapacity) {
    NDDOSystem pair;
    const auto* p = ATV::semiempirical::nddo_parameter(
        ATV::semiempirical::SemiEmpiricalMethod::AM1, 6);
    pair.atoms = {{6, 0, 8, 9, p->core_charge, p},
                  {6, 9, 17, 9, p->core_charge, p}};
    pair.n_orbitals = 18;
    std::array<ATV::StorageReal, 2> x{0, 1}, y{}, z{};
    NDDOTwoCenterIntegralBlock value;
    value.values.fill(731.0);
    EXPECT_THROW(build_two_center_integral_block(pair, x.data(), y.data(),
                                                 z.data(), 1, 0, value),
                 std::runtime_error);
    pair.atoms[1].n_orbitals = 1;
    for (const int count : {0, 2, 3}) {
        pair.atoms[0].n_orbitals = count;
        EXPECT_THROW(build_two_center_integral_block(pair, x.data(), y.data(),
                                                     z.data(), 1, 0, value),
                     std::runtime_error);
    }
    for (double entry : value.values)
        EXPECT_EQ(entry, 731.0);
}
