#include "atomiverse/cpu/potentials/gb_hct.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"md.gb-hct-cpu", Backend::cpu, Scope::warm_e2e, "HCT with ACE on a periodic charged lattice", {"periodic"}})
{
    gb_lattice<cpu::GbHct>(s, s.size(37));
}
} // namespace
