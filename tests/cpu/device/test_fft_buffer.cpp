/// @file tests/cpu/device/test_fft_buffer.cpp
/// @brief Unit tests of cpu/device/fft_buffer.h.

#include <limits>
#include <new>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/device/fft_buffer.h"

using ATV::cpu::device::FftBuffer;

TEST(FftBuffer, ResizeToTheSameSizeKeepsTheContents)
{
    FftBuffer<double> buffer(3);
    double* memory = buffer.data();
    memory[2] = 5.0;
    buffer.resize(3);
    EXPECT_EQ(buffer.data(), memory);
    EXPECT_EQ(buffer.data()[2], 5.0);
}

TEST(FftBuffer, ResizeWithoutMemoryLeavesAnEmptyBuffer)
{
    FftBuffer<double> buffer(3);
    EXPECT_THROW(buffer.resize(std::numeric_limits<std::size_t>::max() / 16), std::bad_alloc);
    EXPECT_EQ(buffer.size(), 0U);
    EXPECT_EQ(buffer.data(), nullptr);
}

TEST(FftBuffer, ResizeToZeroIsEmpty)
{
    FftBuffer<fftw_complex> buffer(3);
    buffer.resize(0);
    EXPECT_EQ(buffer.size(), 0U);
    EXPECT_EQ(buffer.data(), nullptr);
}

TEST(FftBuffer, MoveTakesTheMemory)
{
    FftBuffer<double> source(3);
    const double* memory = source.data();
    FftBuffer<double> target(std::move(source));
    EXPECT_EQ(target.data(), memory);
    EXPECT_EQ(target.size(), 3U);
    FftBuffer<double> assigned(7);
    assigned = std::move(target);
    EXPECT_EQ(assigned.data(), memory);
    EXPECT_EQ(assigned.size(), 3U);
}
