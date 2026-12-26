/// @brief Weighted CHARMM chains with ordinary LJ and Coulomb exclusions.
#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using ChainList = ATV::cpu::md::NeighborList<>;
constexpr auto chain_backend = atv_perf::Backend::cpu;
#include "charmm.h"
