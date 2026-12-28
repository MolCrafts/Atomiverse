/// @file tests/cpu/scf/internal/test_core_derivatives.cpp
/// @brief Unit tests of cpu/scf/internal/core_derivatives.h: the shell-pair
///        blocks of `core_derivative_pair` against PySCF 2.15.1 / libcint 6.2.0.
#include "../../../support/reference.h"
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

namespace
{
namespace native = ATV::cpu::scf::native;
using ATV::cpu::scf::internal::core_derivative_pair;

struct Shell
{
    int l{}, atom{};
    std::array<double, 3> xyz{};
    std::vector<double> alpha, coeff;
    void read(atv_test::Reference& in) { in(l, atom, xyz, alpha, coeff); }
    [[nodiscard]] native::ShellBlock block() const
    {
        return {static_cast<int>(alpha.size()),
                alpha.data(),
                coeff.data(),
                {xyz[0], xyz[1], xyz[2]},
                l,
                (l + 1) * (l + 2) / 2,
                0};
    }
};
struct Nucleus : native::Atom
{
    void read(atv_test::Reference& in) { in(Z, pos); }
};
/// One Cartesian shell each of s, p, d and f among four nuclei. The blocks
/// follow each other for every bra and every ket up to it.
struct Reference
{
    std::vector<Shell> shells;
    std::vector<Nucleus> centers;
    std::vector<double> blocks;
    void read(atv_test::Reference& in) { in(shells, centers, blocks); }
    [[nodiscard]] std::vector<native::Atom> nuclei() const { return {centers.begin(), centers.end()}; }
};
Reference load() { return atv_test::Reference::load<Reference>("core_derivatives"); }

std::vector<double> pair_block(const native::ShellBlock& bra, const native::ShellBlock& ket,
                               const std::vector<native::Atom>& nuclei)
{
    std::vector<double> out((14 + 3 * nuclei.size()) * bra.n_cart * ket.n_cart, 7.);
    core_derivative_pair(bra, ket, nuclei, out.data());
    return out;
}
/// Values to 1e-8 Ha, derivatives to 3e-6 Ha/Bohr.
double tolerance(std::size_t component) { return component < 2 ? 1e-8 : 3e-6; }
} // namespace

// PySCF 2.15.1, shells 4 and 10. The bra
// center derivatives have the opposite sign from ipkin and ipnuc.
TEST(CoreDerivatives, CoreDerivativePairMatchesLibcintForContractedG)
{
    const double alpha[] = {.9, .4};
    const double coeff[] = {.7470751769771943, .03442592325631634};
    const auto block = pair_block({2, alpha, coeff, {0, 0, 0}, 4, 15, 0}, {2, alpha, coeff, {.2, -.6, .8}, 4, 15, 0},
                                  {{1, {0, 0, 0}}, {1, {.2, -.6, .8}}, {1, {-.7, .3, .1}}, {1, {.1, .5, .7}}});
    constexpr int n = 15 * 15;
    EXPECT_NEAR(block[0], .9907033567706655, 1e-11);
    EXPECT_NEAR(block[n], -2.0621969577545247, 1e-11);
    EXPECT_NEAR(block[std::size_t{2} * n], .6991875367524412, 1e-11);
    EXPECT_NEAR(block[5 * n - 1], 1.6645371774420656, 1e-11);
    EXPECT_NEAR(block[std::size_t{8} * n], -.7063552205882282, 1e-11);
    EXPECT_NEAR(block[11 * n - 1], -1.8202871281609483, 1e-11);
}

TEST(CoreDerivatives, CoreDerivativePairMatchesLibcintThroughF)
{
    const auto reference = load();
    std::size_t offset = 0;
    for (std::size_t a = 0; a < reference.shells.size(); ++a)
    {
        for (std::size_t b = 0; b <= a; ++b)
        {
            const auto bra = reference.shells[a].block();
            const auto ket = reference.shells[b].block();
            const auto block = pair_block(bra, ket, reference.nuclei());
            ASSERT_LE(offset + block.size(), reference.blocks.size());
            const std::size_t n = static_cast<std::size_t>(bra.n_cart) * ket.n_cart;
            for (std::size_t i = 0; i < block.size(); ++i)
                EXPECT_NEAR(block[i], reference.blocks[offset + i], tolerance(i / n)) << a << ',' << b << ' ' << i;
            offset += block.size();
        }
    }
    EXPECT_EQ(offset, reference.blocks.size());
}

TEST(CoreDerivatives, CoreDerivativePairIsTranslationInvariantAndExchangesCenters)
{
    const auto reference = load();
    const auto nuclei = reference.nuclei();
    // The component of (b, a) that holds the component c of (a, b).
    const std::size_t swap[] = {0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10};
    for (const auto& first : reference.shells)
    {
        for (const auto& second : reference.shells)
        {
            const auto bra = first.block();
            const auto ket = second.block();
            const auto ab = pair_block(bra, ket, nuclei);
            const auto ba = pair_block(ket, bra, nuclei);
            const std::size_t rows = bra.n_cart;
            const std::size_t cols = ket.n_cart;
            const std::size_t n = rows * cols;
            for (std::size_t c = 0; c < 14 + 3 * nuclei.size(); ++c)
            {
                for (std::size_t k = 0; k < n; ++k)
                    EXPECT_NEAR(ab[c * n + k], ba[(c < 14 ? swap[c] : c) * n + k % cols * rows + k / cols], 1e-10);
            }
            for (std::size_t x = 0; x < 3; ++x)
            {
                for (std::size_t k = 0; k < n; ++k)
                {
                    EXPECT_NEAR(ab[(2 + x) * n + k] + ab[(5 + x) * n + k], 0., 1e-10);
                    double attraction = ab[(8 + x) * n + k] + ab[(11 + x) * n + k];
                    for (std::size_t c = 0; c < nuclei.size(); ++c)
                        attraction += ab[(14 + 3 * c + x) * n + k];
                    EXPECT_NEAR(attraction, 0., 1e-10);
                }
            }
        }
    }
}
