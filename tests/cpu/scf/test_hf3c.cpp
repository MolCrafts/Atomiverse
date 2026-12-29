/// @file tests/cpu/scf/test_hf3c.cpp
#include "atomiverse/cpu/scf/hf3c.h"
#include <gtest/gtest.h>
#include <limits>

using ATV::cpu::scf::HF3c;

TEST(HF3c, ConstructorKeepsReferenceControls)
{
    const HF3c method{1, std::array{5, 4}, 1e-10, 40};
    EXPECT_EQ(method.charge(), 1);
    EXPECT_EQ(method.occupations(), (std::array{5, 4}));
    EXPECT_DOUBLE_EQ(method.tol(), 1e-10);
    EXPECT_EQ(method.max_iter(), 40);
    EXPECT_FALSE(HF3c{}.occupations());
}

TEST(HF3c, ConstructorRejectsInvalidControls)
{
    EXPECT_THROW((HF3c{0, std::array{-1, 0}}), std::invalid_argument);
    EXPECT_THROW((HF3c{0, {}, 0}), std::invalid_argument);
    EXPECT_THROW((HF3c{0, {}, 1e-9, 0}), std::invalid_argument);
}

TEST(HF3c, CalcEnergyRefusesMalformedGeometryBeforeSCF)
{
    HF3c method;
    ATV::cpu::Frame frame(2);
    frame.meta.get(ATV::kEnergy) = 17;
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    frame.span(ATV::kAtom_atomic_number)[1] = 1;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    frame.span(ATV::kAtom_x)[1] = std::numeric_limits<ATV::StorageReal>::infinity();
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    frame.span(ATV::kAtom_x)[1] = 1;
    frame.span(ATV::kAtom_atomic_number)[1] = 55;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    frame.block("atoms").erase("atomic_number");
    EXPECT_THROW(method.calc_energy(frame), std::exception);
    EXPECT_DOUBLE_EQ(frame.meta.get(ATV::kEnergy), 17);
}
