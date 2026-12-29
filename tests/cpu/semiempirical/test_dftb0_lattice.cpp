/// @file tests/cpu/semiempirical/test_dftb0_lattice.cpp
#include "../../../src/cpu/semiempirical/dftb0_lattice.h"
#include <gtest/gtest.h>

using ATV::cpu::semiempirical::internal::Dftb0Lattice;

TEST(Dftb0Lattice, RepresentativeCountsEveryUndirectedBondOnce)
{
    // (a,b,n) and (b,a,-n) are the same bond. Only the on-site term is excluded.
    EXPECT_TRUE(Dftb0Lattice::representative(0, 1, {0, 0, 0}));
    EXPECT_TRUE(Dftb0Lattice::representative(0, 1, {-1, 0, 2}));
    EXPECT_FALSE(Dftb0Lattice::representative(1, 0, {1, 0, -2}));
    EXPECT_FALSE(Dftb0Lattice::representative(0, 0, {0, 0, 0}));
    EXPECT_TRUE(Dftb0Lattice::representative(0, 0, {0, 1, -2}));
    EXPECT_FALSE(Dftb0Lattice::representative(0, 0, {0, -1, 2}));
}

TEST(Dftb0Lattice, AddVirialKeepsSelfImageStrain)
{
    // E = |d|^2/2 for the single representative of a pair of opposite
    // translations. The atomic force vanishes, but -dE/de = -d d^T.
    Dftb0Lattice::Tensor virial{};
    Dftb0Lattice::add_virial(virial, {2, -1, 3}, {2, -1, 3});
    EXPECT_EQ(virial, (Dftb0Lattice::Tensor{-4, -1, -9, 2, -6, 3}));
}

TEST(Dftb0Lattice, AddVirialUsesTensorShear)
{
    // For E = d_x and d = (0,2,0), a symmetric xy shear changes E
    // by 2 times the strain. Both xy and yx enter the contraction.
    Dftb0Lattice::Tensor virial{};
    Dftb0Lattice::add_virial(virial, {1, 0, 0}, {0, 2, 0});
    EXPECT_EQ(virial, (Dftb0Lattice::Tensor{0, 0, 0, -1, 0, 0}));
}
TEST(Dftb0Lattice, ImageDensityConjugatesTheOppositeTriangle)
{
    // k=(1/4,0,0), n=(1,0,0). For P_10=2+3i, Re(i P_10)=-3 and Re(i P_01)=3.
    const std::complex<double> p[] = {{1, 0}, {2, 3}, {}, {1, 0}};
    EXPECT_DOUBLE_EQ(Dftb0Lattice::image_density(p, 2, 0, 1, {0, 1}), -3.);
    EXPECT_DOUBLE_EQ(Dftb0Lattice::image_density(p, 2, 1, 0, {0, 1}), 3.);
    const double real[] = {1, 2, 0, 1};
    EXPECT_DOUBLE_EQ(Dftb0Lattice::image_density(real, 2, 0, 1, {-1, 0}), -2.);
}
