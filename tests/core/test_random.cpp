/// @file tests/core/test_random.cpp
/// @brief Unit tests of core/random.h. The expected numbers come from the
///        distributions of libstdc++ 11.5 (GCC 11.5, aarch64), printed with 17 digits.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "atomiverse/core/random.h"

using namespace ATV::random;

namespace
{

template <typename Draw, typename G>
auto draws(Draw draw, G& rng, int count)
{
    std::vector<decltype(draw(rng))> values;
    values.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i)
        values.push_back(draw(rng));
    return values;
}

void expect_close(const std::vector<double>& actual, const std::vector<double>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i], 1e-14) << i;
}

} // namespace

TEST(Random, UniformRealRepeatsLibstdcxx)
{
    std::mt19937_64 wide(42);
    expect_close(draws(UniformReal(-2.5, 4), wide, 4),
                 {2.4085109642045035, 1.6537040600555333, 2.3889438048621727, -1.6142275563891588});
    EXPECT_EQ(wide(), 16662371453428439381U);
    std::mt19937 narrow(42);
    expect_close(draws(UniformReal(-2.5, 4), narrow, 4),
                 {2.6775293978709991, -1.3076738786931048, 2.567991484482298, 1.3795260502703677});
    EXPECT_EQ(narrow(), 670094950U);
}

TEST(Random, NormalRepeatsLibstdcxx)
{
    std::mt19937_64 wide(42);
    expect_close(draws(Normal(1.5, 2), wide, 5), {2.9099765328417195, 4.0876408465458738, 0.35181038655947661,
                                                  2.2959547923675778, -2.3133706896609292});
    EXPECT_EQ(wide(), 5052085463162682550U);
    std::mt19937 narrow(42);
    expect_close(draws(Normal(1.5, 2), narrow, 5), {0.39953101115901291, 2.5308661393824026, 2.4477217113324445,
                                                    4.2369002444321495, -0.33365374649737944});
    EXPECT_EQ(narrow(), 249467210U);
}

TEST(Random, UniformIntRepeatsLibstdcxx)
{
    const std::size_t most = (std::size_t{1} << 31) + (std::size_t{1} << 30);
    std::mt19937_64 wide(42);
    EXPECT_EQ(draws(UniformInt<int>(-3, 9), wide, 12), (std::vector<int>{6, 5, 6, -2, 8, -2, 4, 1, 0, 2, -3, 3}));
    EXPECT_EQ(draws(UniformInt<std::size_t>(0, most), wide, 4),
              (std::vector<std::size_t>{2207413324, 2053009859, 2662503128, 3046308054}));
    EXPECT_EQ(wide(), 13894429094723042358U);
    std::mt19937 narrow(42);
    EXPECT_EQ(draws(UniformInt<int>(-3, 9), narrow, 12), (std::vector<int>{1, 7, 9, -1, 6, 7, 4, 4, -1, 2, -1, -2}));
    EXPECT_EQ(draws(UniformInt<std::size_t>(0, most), narrow, 4),
              (std::vector<std::size_t>{187100407, 1479344215, 1074950679, 1936326986}));
    EXPECT_EQ(narrow(), 613608295U);
}

TEST(Random, UniformIntRejectsBiasedWords)
{
    // Half of all words are rejected at this range.
    std::mt19937_64 rng(7);
    EXPECT_EQ(draws(UniformInt<std::size_t>(0, std::size_t{1} << 63), rng, 5),
              (std::vector<std::size_t>{8755758169312616625U, 8226447053392166523U, 1303000185656569710U,
                                        8307587821880615459U, 2371864540489427440U}));
    EXPECT_EQ(rng(), 13243022433781402340U);
}

TEST(Random, UniformIntReachesTheWholeWord)
{
    std::mt19937_64 rng(3);
    std::mt19937_64 words(3);
    EXPECT_EQ(UniformInt<std::uint64_t>(0, UINT64_MAX)(rng), words());
}

TEST(Random, WeightedIndexRepeatsLibstdcxx)
{
    std::mt19937_64 rng(42);
    auto index = [](auto& g) { return weighted_index({1, 0, 3, 0.5}, g); };
    EXPECT_EQ(draws(index, rng, 16), (std::vector<std::size_t>{2, 2, 2, 0, 3, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 3}));
    EXPECT_EQ(weighted_index({2}, rng), 0U);
    // std::bernoulli_distribution(0.5) compares the same draw.
    auto coin = [](auto& g) { return static_cast<int>(canonical(g) < 0.5); };
    EXPECT_EQ(draws(coin, rng, 8), (std::vector<int>{0, 1, 1, 1, 0, 1, 1, 1}));
    EXPECT_EQ(rng(), 2654745661507182789U);
}
