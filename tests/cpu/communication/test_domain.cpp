/// @file tests/cpu/communication/test_domain.cpp
/// @brief Unit tests of `cpu::md::mpi::DomainDecomposition`
///        (cpu/communication/domain.h).

#include <gtest/gtest.h>

#include <array>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

TEST(DomainDecomposition, BindRefreshesStaleRowsAtUnchangedPopulation) {
    cpu::Frame frame(3);
    frame.rebuild_tag_index(0, 3);
    frame.add_bond(0, 1, 0);
    cpu::md::mpi::DomainDecomposition dd;
    dd.bind(frame);
    dd.bind(frame);
    EXPECT_EQ(dd.tag_to_local.at(0), 0);
    auto tags = frame.span(kAtom_tag);
    std::swap(tags[0], tags[1]);
    dd.bind(frame);
    EXPECT_EQ(dd.tag_to_local.at(0), 1);
    EXPECT_EQ(dd.tag_to_local.at(1), 0);
    dd.tag_to_local.at(2) = frame.nlocal();
    tags[2] = 17;
    dd.bind(frame);
    EXPECT_FALSE(dd.tag_to_local.contains(2));
    EXPECT_EQ(dd.tag_to_local.at(17), 2);
}

/// With explicit cut planes the fractional subdomain bounds are the cuts of
/// this rank's coordinate; the (here tilted) cell does not enter.
TEST(DomainDecomposition, ComputeSubloSubhiTakesCutsOfOwnCoordinate) {
    Mat3 cell = Mat3::diagonal(20.0, 10.0, 16.0);
    cell(0, 1) = 4.0;
    cell(1, 0) = 3.0;
    const cpu::Box box(cell);
    cpu::md::mpi::DomainDecomposition dd;
    dd.dims[0] = 2;
    dd.coords[0] = 0;
    dd.sublo[0] = 0.0;
    dd.subhi[0] = 10.0;
    dd.sublo[1] = 0.0;
    dd.subhi[1] = 10.0;
    dd.sublo[2] = 0.0;
    dd.subhi[2] = 16.0;
    dd.face_neighbors = std::array<int, 6>{1, 1, 0, 0, 0, 0};
    dd.cuts[0] = {0.0, 0.3, 1.0};
    dd.compute_sublo_subhi(box);
    EXPECT_DOUBLE_EQ(dd.sublo[0], 0.0);
    EXPECT_DOUBLE_EQ(dd.subhi[0], 0.3);
}
