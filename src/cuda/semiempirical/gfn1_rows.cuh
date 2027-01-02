#pragma once
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"

namespace ATV::cuda::semiempirical::internal
{
// Expand the registered cluster CSR in Frame order, one row of partners per
// atom. The unscreened molecular gamma matrix requires every distinct pair
// within the cutoff [Bohr]: a missing one sets error to -6.
void molecular_rows(const PairList& list, int atoms, const Gfn1Geometry::Vector* xyz, double cutoff_bohr, int* rows,
                    int* error, cudaStream_t stream);
} // namespace ATV::cuda::semiempirical::internal
