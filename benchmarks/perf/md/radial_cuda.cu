/// @brief Matched radial MD on CUDA.
#include "../harness/perf.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "atomiverse/cuda/potentials/pair_damped_coulomb.cuh"
#include "atomiverse/cuda/potentials/pair_dpd.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "atomiverse/cuda/potentials/pair_morse.cuh"
#include "atomiverse/cuda/potentials/pair_wca.cuh"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"

namespace backend = ATV::cuda;
using RadialList = ATV::cuda::NeighborList;
constexpr auto radial_backend = atv_perf::Backend::cuda;
#include "radial.h"
