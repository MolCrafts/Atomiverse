#pragma once
#ifdef ATV_HAS_NEIGHBOR
#include "../../../src/cuda/neighbor/atom_cell_sort.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace atv_test {
inline void cycle_owned_rows(ATV::cuda::Frame& device) {
    using namespace ATV;
    cuda::md::nlist::AtomCellSortBuffers buffers;
    buffers.resize(3);
    const int order[] = {2, 0, 1};
    cuda::fixed_t forces[3]{};
    ImageInt images[9]{};
    for (int i = 0; i < 3; ++i) {
        cuda::encode_force(i + 1., forces[i]);
        images[3 * i] = i + 4;
    }
    ASSERT_EQ(cudaMemcpy(device.atoms.fx, forces, sizeof(forces),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device.atoms.image, images, sizeof(images),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(buffers.perm.data(), order, sizeof(order),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    cuda::md::nlist::apply_permutation_owned(device, buffers.perm.data(), 3,
                                             buffers);
    std::int64_t tags[3]{};
    ASSERT_EQ(cudaMemcpy(tags, device.atoms.tag, sizeof(tags),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (int i = 0; i < 3; ++i)
        ASSERT_EQ(tags[i], 10 + order[i]);
}
} // namespace atv_test
#endif
