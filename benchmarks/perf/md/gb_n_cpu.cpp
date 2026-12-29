#include "atomiverse/cpu/potentials/gb_n.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case md.gb-n-cpu --size 37 --threads 1 (50,653 atoms, 10 Å cutoff, ACE).
// Matched Python Evaluate.run vs OpenMM 8.6.1.dev-b399af4 CPU Context.getState
// (energy and forces, one thread each, best of five alternating calls after warmup).
// AMD EPYC 9655, Atomiverse 0.3243 s, OpenMM 1.2463 s.
ATV_PERF_CASE(
    s, {"md.gb-n-cpu", Backend::cpu, Scope::warm_e2e, "GBn with ACE on a periodic charged lattice", {"periodic"}})
{
    gb_lattice<cpu::GbN>(s, s.size(37));
}
} // namespace
