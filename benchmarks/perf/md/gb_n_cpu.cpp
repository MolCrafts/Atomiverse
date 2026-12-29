#include "atomiverse/cpu/potentials/gb_n.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"md.gb-n-cpu", Backend::cpu, Scope::warm_e2e, "GBn with ACE on a periodic charged lattice", {"periodic"}})
{
    gb_lattice<cpu::GbN>(s, s.size(37));
}
} // namespace
