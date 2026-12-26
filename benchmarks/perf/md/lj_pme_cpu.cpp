/// @brief Full LJ-PME MD on CPU.
#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/longrange/lj_pme.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
namespace backend = ATV::cpu;
using LJList = ATV::cpu::md::NeighborList<>;
constexpr auto lj_pme_backend = atv_perf::Backend::cpu;
#include "lj_pme.h"
