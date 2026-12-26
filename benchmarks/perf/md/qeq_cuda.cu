/// @brief Bulk point-charge MD on CUDA.
#include "../harness/perf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"

namespace backend = ATV::cuda;
using QEqList = ATV::cuda::NeighborList;
constexpr auto qeq_backend = atv_perf::Backend::cuda;
#include "qeq_bulk.h"
