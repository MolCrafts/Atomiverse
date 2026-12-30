#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case md.gb-obc2-cpu --variant salt --size 37 --threads 1 --warmup 1 --repeats 5
// 50,653 atoms, periodic 10 Å cutoff, kappa 0.125 Å⁻¹, ACE, K = 138.93545764498222 kJ nm/mol/e².
// AMD EPYC 9655, one thread each, energy and forces, best of five alternating batches of five.
// Native 0.293925 s, OpenMM 8.6.1.dev-b399af4 CPU 1.23327 s.
ATV_PERF_CASE(s, {"md.gb-obc2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "OBC-II with ACE on a periodic charged lattice",
                  {"periodic", "salt"}})
{
    gb_lattice<cpu::GbObc2>(s, s.size(16));
}
} // namespace
