/// @brief Fixed plates with a moving, alternating ionic electrolyte.
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/fix_freeze.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/electrodes/charging_work.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"

#include <chrono>

namespace backend = ATV::cpu;
using PlateList = ATV::cpu::md::NeighborList<>;
constexpr auto plate_backend = atv_perf::Backend::cpu;
#include "const_pot_bo.h"
