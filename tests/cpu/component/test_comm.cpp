/// @file tests/cpu/component/test_comm.cpp
/// @brief Unit tests of `cpu::ForwardPacker` (cpu/component/comm.h): the
///        default hooks are a no-op (nothing packed, nothing unpacked).

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/comm.h"

using namespace ATV;

namespace
{

class DefaultPacker : public cpu::ForwardPacker
{
};

} // namespace

TEST(ForwardPacker, CommForwardDefaultsToZero)
{
    DefaultPacker p;
    EXPECT_EQ(p.comm_forward(), 0);
}

TEST(ForwardPacker, PackForwardCommDefaultWritesNothing)
{
    DefaultPacker p;
    int list[] = {0};
    int pbc[] = {1, 0, 0};
    double buf[3] = {1.0, 2.0, 3.0};
    EXPECT_EQ(p.pack_forward_comm(1, list, buf, 1, pbc), 0);
    EXPECT_DOUBLE_EQ(buf[0], 1.0);
}

TEST(ForwardPacker, UnpackForwardCommDefaultIsNoOp)
{
    DefaultPacker p;
    double buf[3] = {9.0, 8.0, 7.0};
    p.unpack_forward_comm(1, 0, buf);
    EXPECT_DOUBLE_EQ(buf[0], 9.0);
}
