/// @brief Matched radial MD on CPU.
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_fene.h"
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/cpu/potentials/pair_coul_soft.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/cpu/potentials/pair_wca.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"

namespace backend = ATV::cpu;
using RadialList = ATV::cpu::md::NeighborList<>;
#include "radial.h"

ATV_PERF_CASE(s, {"md.radial-cpu", atv_perf::Backend::cpu,
                  atv_perf::Scope::steady_loop,
                  "Radial pair styles on a distorted lattice", radial_styles}) {
    run_radial(s);
}
