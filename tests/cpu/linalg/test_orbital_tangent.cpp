/// @file tests/cpu/linalg/test_orbital_tangent.cpp
/// @brief Rectangular complex orbital products within an existing team.
#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <complex>
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::linalg;
using Complex = std::complex<double>;

// Rank-one factors with integer entries give exact complex products. Odd
// dimensions exercise both leading dimensions and the last partial panel.
constexpr std::size_t rows = 131;
constexpr std::size_t depth = 103;
constexpr std::size_t cols = 113;

TEST(OrbitalTangent, CMulContractsEveryRowInTeam)
{
    auto a = CplxMatrix::from_shape({rows, depth});
    auto b = CplxMatrix::from_shape({depth, cols});
    for (std::size_t k = 0; k < depth; ++k)
    {
        for (std::size_t i = 0; i < rows; ++i)
            a(i, k) = Complex(i, 1);
        for (std::size_t j = 0; j < cols; ++j)
            b(k, j) = Complex(1, j);
    }
    CplxMatrix result;
#ifdef _OPENMP
#pragma omp parallel num_threads(4)
#pragma omp single
#endif
    result = c_mul(a, b);
    ASSERT_EQ(result.shape(0), rows);
    ASSERT_EQ(result.shape(1), cols);
    for (std::size_t i = 0; i < rows; ++i)
    {
        for (std::size_t j = 0; j < cols; ++j)
            EXPECT_EQ(result(i, j), static_cast<double>(depth) * Complex(i, 1) * Complex(1, j));
    }
}

TEST(OrbitalTangent, CDaggerMulConjugatesEveryColumnInTeam)
{
    auto a = CplxMatrix::from_shape({depth, rows});
    auto b = CplxMatrix::from_shape({depth, cols});
    for (std::size_t k = 0; k < depth; ++k)
    {
        for (std::size_t i = 0; i < rows; ++i)
            a(k, i) = Complex(i, 1);
        for (std::size_t j = 0; j < cols; ++j)
            b(k, j) = Complex(1, j);
    }
    CplxMatrix result;
#ifdef _OPENMP
#pragma omp parallel num_threads(4)
#pragma omp single
#endif
    result = c_dagger_mul(a, b);
    ASSERT_EQ(result.shape(0), rows);
    ASSERT_EQ(result.shape(1), cols);
    for (std::size_t i = 0; i < rows; ++i)
    {
        for (std::size_t j = 0; j < cols; ++j)
            EXPECT_EQ(result(i, j), static_cast<double>(depth) * Complex(i, -1) * Complex(1, j));
    }
}
} // namespace
