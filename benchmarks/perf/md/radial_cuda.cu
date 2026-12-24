/// @brief Matched radial MD on CUDA.
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "atomiverse/cuda/potentials/pair_morse.cuh"
#include "atomiverse/cuda/potentials/pair_wca.cuh"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"

namespace backend = ATV::cuda;
using RadialList = ATV::cuda::NeighborList;
#include "radial.h"

ATV_PERF_CASE(s, {"md.radial-cuda", atv_perf::Backend::cuda,
                  atv_perf::Scope::steady_loop,
                  "Radial pair styles on a distorted lattice", radial_styles}) {
    run_radial(s);
}
