/// @brief Full LJ-PME MD on CUDA.
#include "../harness/perf.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/longrange/lj_pme.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
namespace backend = ATV::cuda;
using LJList = ATV::cuda::NeighborList;
constexpr auto lj_pme_backend = atv_perf::Backend::cuda;
#include "lj_pme.h"
