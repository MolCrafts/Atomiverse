/// @file tests/cuda/semiempirical/internal/test_gfn2_interactions.cu
/// @brief Fixed-state polar molecule checks in atomic units.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/semiempirical/internal/gfn2_interactions.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using G = ATV::cuda::semiempirical::internal::Gfn2Interactions;
constexpr int numbers[] = {6, 8, 7, 1, 1, 1};

class Gfn2Interactions : public ::testing::Test
{
  public:
    struct Data
    {
        double xyz[18] = {0,    0,    0,   1.21, .04,  -.03, -.68,  1.17, .10,
                          -.55, -.93, .04, -.21, 2.02, .36,  -1.67, 1.13, -.11};
        int rows[30] = {5, 2, 3, 4, 1, 0, 2, 3, 4, 5, 0, 1, 3, 5, 4, 0, 1, 2, 4, 5, 0, 1, 2, 3, 5, 0, 1, 2, 3, 4};
        double state[63] = {-.13, -.17, .12, .31, .05, .23, -.08, -.15, -.18};
    } input{}, *device = nullptr;
    G model{numbers};

    void SetUp() override
    {
        for (auto& x : input.xyz)
            x *= ATV::units::kAngstromInBohr;
        for (int i = 0; i < 6; ++i)
        {
            const double b = (i - 2.25) * .023;
            const double moments[] = {b, -.7 * b, .4 * b, .5 * b, -.4 * b, .8 * b, .6 * b, .2 * b, -1.3 * b};
            std::copy_n(moments, 3, input.state + 9 + 3 * i);
            std::copy_n(moments + 3, 6, input.state + 27 + 6 * i);
        }
        ASSERT_EQ(cudaMalloc(&device, sizeof(Data)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device, &input, sizeof(Data), cudaMemcpyHostToDevice), cudaSuccess);
    }

    void TearDown() override { cudaFree(device); }

    static void check(const double* source, std::span<const double> reference, double floor = 1.e-14)
    {
        std::array<double, 63> output{};
        ASSERT_LE(reference.size(), output.size());
        ASSERT_EQ(cudaMemcpy(output.data(), source, reference.size_bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        for (std::size_t i = 0; i < reference.size(); ++i)
            EXPECT_NEAR(output[i], reference[i], std::max(floor, 1.e-9 * std::abs(reference[i]))) << i;
    }
};

TEST_F(Gfn2Interactions, EvaluateMatchesPolarFormamide)
{
    model.prepare(device->xyz, device->rows, nullptr);
    const auto result = model.evaluate(device->state, nullptr);
    int error = -1;
    ASSERT_EQ(cudaMemcpy(&error, result.error, sizeof(error), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(error, 0);
    G::Energy e{};
    ASSERT_EQ(cudaMemcpy(&e, result.energy, sizeof(e), cudaMemcpyDeviceToHost), cudaSuccess);
    // Atomiverse CPU FP64 c02478e955, nonplanar formamide above. Evaluation::unpack,
    // coulomb_matrix, aes_eval, d4_of(final=false), shell_potential at the supplied
    // state, without an SCC solve. Order as in pack(). Potentials in atomic units.
    constexpr double expected[] = {
        0.032896169402268062,
        0.00091080337263333344,
        -4.0718438085203122e-05,
        -0.0016359644571495736,
    };
    constexpr double charges[] = {.30, -.43, -.28, .08, .15, .18};
    constexpr double aes[] = {
        0.0047393213515762953, 0.0029143731789428627, 0.0068792721650946806,
        0.0044956703583251927, 0.0041262894566719945, 0.00080885330571317776,
    };
    constexpr double d4[] = {
        0.00029953525292324167, 0.00036341625535177719, 0.00038328195126027126,
        0.00087764093343362863, 0.00069122015386692667, 0.00061065807966664452,
    };
    constexpr double potential[] = {
        -0.04485044018208275,    -0.050064949332936606,   0.087288407638366178,    0.1006696377408615,
        -0.00037494006227594898, 0.0038011104288075926,   -0.042332923278430336,   -0.012081878079678981,
        -0.032906808291503345,   -0.012994156438806987,   0.0010149339530198601,   0.00089047831481012382,
        -0.0062718725838155371,  -0.0024974574497098828,  0.0018425071054649286,   -0.01760550680857427,
        0.0018574094038687522,   -0.00012492679442965794, -0.014918014826361395,   -0.0028396808493732391,
        0.00056789770215399699,  -0.006788441207297588,   0.0020988441333158244,   0.0026422512635923779,
        6.8959547692677182e-05,  -0.0068795654843936014,  0.0024218782812729803,   -0.0034746777432616478,
        0.00098988722008122782,  0.00065432205822012549,  0.00022346823808330009,  -7.119047693950742e-05,
        0.00032442399287455585,  0.0029427537423605547,   0.0019746945439513696,   0.00060021385162873947,
        0.00010165995719244505,  0.0001669016078943289,   -0.00020523837849328278, 0.0034432594488656961,
        0.0058846023255856705,   0.0050731193370076259,   0.0033731379574827585,   0.0021646202483394032,
        0.00085335002423839266,  -0.003614670383432203,   -0.0032492682929216158,  -0.00019376643826769641,
        0.00042082798383872411,  -0.00026949394904294519, -9.5629162213972248e-07, -0.00043762959363698623,
        -0.00049426352102982767, -0.0042990618126825418,  0.00027943444741274998,  -0.0025633822824365437,
        -0.00032699165725662396, -0.0054904464814758882,  -0.00022716538673824092, 0.0022445585594842378,
        -0.0017902526865148476,  0.00050354768339645848,  -0.00017345290995294995,
    };
    static_assert(std::size(potential) == 63);
    constexpr double neutral_energy = -0.0018606168895862463;
    constexpr double neutral_shift[] = {0.00036931149739954884, 0.00032017555192683791, 0.00036299813027279061,
                                        0.0012150451990538198,  0.0012149357047751416,  0.0011965681391403733};
    constexpr double energy_floor = 1.e-9 / ATV::units::kHartreeInEv;
    const double energy[] = {e.isotropic, e.cubic, e.anisotropic, e.dispersion};
    for (int k = 0; k < 4; ++k)
        EXPECT_NEAR(energy[k], expected[k], std::max(energy_floor, 1.e-9 * std::abs(expected[k])));
    check(result.charge, charges, 1.e-9);
    check(result.aes, aes);
    check(result.d4, d4);
    check(result.potential, potential);

    // Same geometry, neutral atomic charges. D4 must refresh its weights.
    ASSERT_EQ(cudaMemset(device->state, 0, 9 * sizeof(double)), cudaSuccess);
    const auto neutral = model.evaluate(device->state, nullptr);
    ASSERT_EQ(cudaMemcpy(&e, neutral.energy, sizeof(e), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(e.dispersion, neutral_energy, energy_floor);
    check(neutral.d4, neutral_shift);
}

TEST_F(Gfn2Interactions, PrepareRejectsMissingAndMalformedRows)
{
    EXPECT_THROW((void)model.evaluate(device->state, nullptr), std::logic_error);
    EXPECT_THROW(model.prepare(device->xyz, {}, nullptr), std::invalid_argument);
    for (int bad : {2, 0, -1, 6})
    {
        ASSERT_EQ(cudaMemcpy(device->rows, &bad, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
        model.prepare(device->xyz, device->rows, nullptr);
        const auto result = model.evaluate(device->state, nullptr);
        int error = 0;
        ASSERT_EQ(cudaMemcpy(&error, result.error, sizeof(error), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_NE(error, 0);
    }
    ASSERT_EQ(cudaMemcpy(device->rows, input.rows, sizeof(input.rows), cudaMemcpyHostToDevice), cudaSuccess);
    model.prepare(device->xyz, device->rows, nullptr);
    EXPECT_THROW((void)model.evaluate({}, nullptr), std::invalid_argument);
    const auto result = model.evaluate(device->state, nullptr);
    int error = -1;
    ASSERT_EQ(cudaMemcpy(&error, result.error, sizeof(error), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(error, 0);
}

TEST_F(Gfn2Interactions, EvaluateIncludesOnsiteTermsWithoutPartners)
{
    constexpr int atom[] = {1};
    G hydrogen(atom);
    hydrogen.prepare({device->xyz, 3}, {}, nullptr);
    ASSERT_EQ(cudaMemset(device->state + 1, 0, 9 * sizeof(double)), cudaSuccess);
    const auto r = hydrogen.evaluate({device->state, 10}, nullptr);
    G::Energy e{};
    ASSERT_EQ(cudaMemcpy(&e, r.energy, sizeof(e), cudaMemcpyDeviceToHost), cudaSuccess);
    // Isolated H 1s, Bannwarth et al., JCTC 2019. Only Hubbard U and Gamma survive.
    constexpr double dn = -.13;
    EXPECT_NEAR(e.isotropic, .5 * .405771 * dn * dn, 1.e-14);
    EXPECT_NEAR(e.cubic, -.08 * dn * dn * dn / 3, 1.e-14);
    EXPECT_EQ(e.anisotropic, 0.);
    EXPECT_EQ(e.dispersion, 0.);
    constexpr double shift[] = {.405771 * dn - .08 * dn * dn};
    check(r.potential, shift);
}
} // namespace
