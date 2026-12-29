#include <atomiverse/cuda/semiempirical/internal/gasteiger.cuh>
#include <gtest/gtest.h>

using ATV::cuda::semiempirical::internal::equalize;

TEST(Gasteiger, EqualizePreservesRingSymmetryAcrossScratchSizes)
{
    // Each CH2 has identical neighbors, irrespective of the ring length.
    for (std::size_t count : {6, 700})
    {
        std::vector<std::string> labels(3 * count, "h");
        std::vector<std::size_t> first;
        std::vector<std::size_t> second;
        for (std::size_t i = 0; i < count; ++i)
        {
            labels[i] = "c3";
            first.insert(first.end(), {i, i, i});
            second.insert(second.end(), {(i + 1) % count, count + i, 2 * count + i});
        }
        const auto q = equalize(labels, first, second);
        ASSERT_EQ(q.size(), labels.size());
        EXPECT_LT(q[0], 0);
        for (std::size_t i = 0; i < q.size(); ++i)
            EXPECT_NEAR(q[i], i < count ? q[0] : -0.5 * q[0], 1e-14);
    }
}

TEST(Gasteiger, EqualizeRejectsInvalidTypesAndGraphs)
{
    EXPECT_THROW(equalize({"DU", "h"}, {0}, {1}), std::invalid_argument);
    EXPECT_THROW(equalize({"c3", "h"}, {0}, {2}), std::invalid_argument);
    EXPECT_THROW(equalize({"h", "h"}, {0}, {0}), std::invalid_argument);
    EXPECT_THROW(equalize({"h", "h"}, {0, 1}, {1, 0}), std::invalid_argument);
    EXPECT_THROW(equalize({"h", "h", "h", "h"}, {0, 2}, {1, 3}), std::invalid_argument);
    EXPECT_THROW(equalize({"h", "h", "h"}, {0}, {1}), std::invalid_argument);
}
