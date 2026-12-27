/// @brief Matched Gear MD on CUDA.
#include "../harness/perf.h"
#include "atomiverse/cuda/dynamics/gear_pc.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_born.cuh"

namespace backend = ATV::cuda;
using GearList = ATV::cuda::NeighborList;
constexpr auto gear_backend = atv_perf::Backend::cuda;
#include "gear.h"
