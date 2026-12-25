/// @brief Bent trimers with two coupled constraints at LJ density 0.8.
#include <cmath>
#include <stdexcept>
#include <utility>

#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/fix_lincs.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace backend = ATV::cpu;
using LincsList = ATV::cpu::md::NeighborList<>;
constexpr auto lincs_backend = atv_perf::Backend::cpu;
#include "lincs.h"
