#include "atomiverse/cpu/scf/internal/krhf_fermi.h"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV::cpu::scf::internal;

TEST(KrhfFermi, KrhfFermiFillsRetainedBandsAcrossMesh) {
    KrhfFilling result;
    std::vector<double> spectrum;
    krhf_fermi({{-std::log(3.), std::log(3.)}}, 1, 1, spectrum, result);
    ASSERT_TRUE(result.mu);
    EXPECT_NEAR(*result.mu, 0, 1e-14);
    EXPECT_NEAR(result.occupations[0][0], 1.5, 1e-14);
    EXPECT_NEAR(result.occupations[0][1], 0.5, 1e-14);
    EXPECT_NEAR(result.entropy, -3 * std::log(0.75) - std::log(0.25), 1e-14);

    krhf_fermi({{1}, {1, 1}}, 1, 0.1, spectrum, result);
    EXPECT_NEAR(result.mu.value(), 1 - 0.1 * std::log(2.), 1e-14);
    ASSERT_EQ(result.occupations[0].size(), 1u);
    ASSERT_EQ(result.occupations[1].size(), 2u);
    for (const auto& block : result.occupations)
        for (double occ : block)
            EXPECT_NEAR(occ, 2. / 3, 1e-14);
    EXPECT_NEAR(result.electrons, 1, 1e-14);

    krhf_fermi({{-1, 1}}, 1, 0.001, spectrum, result);
    EXPECT_EQ(result.entropy, 0);
    krhf_fermi({{1}}, 1, 0.1, spectrum, result);
    EXPECT_FALSE(result.mu);
    EXPECT_EQ(result.entropy, 0);
    EXPECT_EQ(result.electrons, 2);
}

TEST(KrhfFermi, KrhfFermiRejectsInvalidPopulationOrWidth) {
    KrhfFilling result;
    std::vector<double> spectrum;
    EXPECT_THROW(krhf_fermi({{1}}, 2, 1, spectrum, result),
                 std::invalid_argument);
    EXPECT_THROW(krhf_fermi({{1}}, 0, 1, spectrum, result),
                 std::invalid_argument);
    EXPECT_THROW(krhf_fermi({{1}}, 1, 0, spectrum, result),
                 std::invalid_argument);
}

TEST(KrhfFermi, KrhfFermiMatchesPyscfSpectrum) {
    // PySCF 2.15.1, periodic-hf/krhf-fermi.jsonl, 1x1x2 at 0.10 Ha.
    KrhfFilling result;
    std::vector<double> spectrum;
    krhf_fermi({{-0.7466047925420848, 1.2196295157054344},
                {-0.5140088396354137, 0.2721388101889864}},
               2, 0.1, spectrum, result);
    EXPECT_NEAR(result.mu.value(), -0.11611073261586645, 1e-12);
    EXPECT_NEAR(result.electrons, 2, 1e-12);
    EXPECT_NEAR(result.entropy, 0.20369171503832278, 1e-12);
    EXPECT_NEAR(result.occupations[0][0], 1.9963521561282829, 1e-12);
    EXPECT_NEAR(result.occupations[0][1], 3.162154737664126e-06, 1e-12);
    EXPECT_NEAR(result.occupations[1][0], 1.963277506015595, 1e-12);
    EXPECT_NEAR(result.occupations[1][1], 0.04036717570138479, 1e-12);
}
