#include "atomiverse/cpu/potentials/gb_obc1.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.gb-obc1-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "OBC-I with ACE on a periodic charged lattice",
                  {"periodic", "salt"}})
{
    gb_lattice<cpu::GbObc1>(s, s.size(37));
}
} // namespace
