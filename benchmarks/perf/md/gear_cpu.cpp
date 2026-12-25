/// @brief Matched Gear MD on CPU.
#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/gear_pc.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_born.h"

namespace backend = ATV::cpu;
using GearList = ATV::cpu::md::NeighborList<>;
constexpr auto gear_backend = atv_perf::Backend::cpu;
#include "gear.h"
