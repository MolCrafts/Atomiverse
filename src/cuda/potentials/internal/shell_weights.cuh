#pragma once
#include "atomiverse/cuda/component/context.cuh"
#include <stdexcept>

namespace ATV::cuda::internal
{
struct ShellWeights
{
    force_t shell[3] = {1, 1, 1};
    const int* counts = nullptr;
    const std::int64_t *partners = nullptr, *tags = nullptr;
    int stride = 0;

    ShellWeights() = default;
    ShellWeights(const Frame& frame, double a12, double a13, double a14)
        : shell{static_cast<force_t>(a12), static_cast<force_t>(a13), static_cast<force_t>(a14)}
    {
        if (a12 == 1 && a13 == 1 && a14 == 1)
            return;
        const auto& a = frame.atoms;
        if (frame.n_bonds() && (!a.nspecial || !a.special || !a.maxspecial || !a.tag))
        {
            throw std::invalid_argument("Pair shell weights require Frame::build_special_list() "
                                        "after adding bonds");
        }
        counts = a.nspecial;
        partners = a.special;
        tags = a.tag;
        stride = a.maxspecial;
    }

    __device__ force_t scale(int i, int j) const
    {
        if (!counts)
            return 1;
        const int* ends = counts + 3 * i;
        const auto* list = partners + static_cast<std::size_t>(i) * stride;
        for (int k = 0; k < ends[2]; ++k)
        {
            if (list[k] == tags[j])
                return shell[static_cast<int>(k >= ends[0]) + static_cast<int>(k >= ends[1])];
        }
        return 1;
    }
};
} // namespace ATV::cuda::internal
