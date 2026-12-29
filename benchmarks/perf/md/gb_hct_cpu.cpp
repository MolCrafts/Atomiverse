#include "atomiverse/cpu/potentials/gb_hct.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case md.gb-hct-cpu --size 37 --threads 1 --json md.gb-hct-cpu.json
// 50,653 atoms, periodic 111 Å cube, 10 Å cutoff, 0.5 Å skin. One thread on AMD EPYC 9655.
ATV_PERF_CASE(s, {"md.gb-hct-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "HCT with ACE on a displaced periodic charged lattice",
                  {"periodic"}})
{
    gb_lattice<cpu::GbHct>(s, s.size(37), 0.25);
}
} // namespace
