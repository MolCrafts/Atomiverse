/// @brief Weighted CHARMM chains with ordinary LJ and Coulomb exclusions.
#include "../harness/perf.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"

namespace backend = ATV::cuda;
using ChainList = ATV::cuda::NeighborList;
constexpr auto chain_backend = atv_perf::Backend::cuda;
#include "charmm.h"
