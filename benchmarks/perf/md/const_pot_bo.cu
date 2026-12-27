/// @brief Fixed plates with a moving, alternating ionic electrolyte.
#include "../harness/perf.h"
#include "atomiverse/cuda/dynamics/const_pot_bo.cuh"
#include "atomiverse/cuda/dynamics/fix_freeze.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/electrodes/charging_work.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_gaussian_coul.cuh"

#include <chrono>

namespace backend = ATV::cuda;
using PlateList = ATV::cuda::NeighborList;
constexpr auto plate_backend = atv_perf::Backend::cuda;
#include "const_pot_bo.h"
