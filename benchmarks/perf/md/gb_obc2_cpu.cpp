#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.gb-obc2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "OBC-II with ACE on a periodic charged lattice",
                  {"periodic", "salt"}})
{
    gb_lattice<cpu::GbObc2>(s, s.size(16));
}
} // namespace
