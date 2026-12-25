/// @brief Bent trimers with two coupled constraints at LJ density 0.8.
#include <cmath>
#include <stdexcept>
#include <utility>

#include "../harness/perf.h"
#include "atomiverse/cuda/dynamics/fix_lincs.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace backend = ATV::cuda;
using LincsList = ATV::cuda::NeighborList;
constexpr auto lincs_backend = atv_perf::Backend::cuda;
#include "lincs.h"
