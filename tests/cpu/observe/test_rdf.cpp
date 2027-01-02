/// @file tests/cpu/observe/test_rdf.cpp
/// @brief Shared snapshot delivery to the trajectory observers.

#include "atomiverse/cpu/observe/msd.h"
#include "atomiverse/cpu/observe/rdf.h"
#include "atomiverse/cpu/observe/vacf.h"

#include <gtest/gtest.h>

using namespace ATV;

TEST(RDF, CaptureColumnsShareOnlyRequestedFieldsWithCorrelators)
{
    const CaptureColumns positions{.positions = true};
    const CaptureColumns displacement{.positions = true, .tags = true, .images = true};
    const CaptureColumns velocity{.velocities = true, .tags = true};
    EXPECT_EQ((RDF{5, 10}.capture_columns()), positions);
    EXPECT_EQ(MSD{1}.capture_columns(), displacement);
    EXPECT_EQ(VACF{1}.capture_columns(), velocity);
}
