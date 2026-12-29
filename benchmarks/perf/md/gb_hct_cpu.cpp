#include "atomiverse/cpu/potentials/gb_hct.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case md.gb-hct-cpu --size 37 --threads 1 --json md.gb-hct-cpu.json
// 50,653 atoms, periodic 111 Å cube, 10 Å cutoff, 0.5 Å skin. One thread on AMD EPYC 9655.
// MT19937 seed 42, ±0.25 Å per axis. OpenMM 8.6.1.dev-b399af4 Reference GBSAHCTForce,
// same coordinates and Coulomb constant, getState(energy, forces). Best of five warm
// alternations (seconds): Python Evaluate 0.299090 vs 2.131383, native 0.237627 vs
// 1.996487 (five samples per native and reference invocation).
ATV_PERF_CASE(s, {"md.gb-hct-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "HCT with ACE on a displaced periodic charged lattice",
                  {"periodic"}})
{
    gb_lattice<cpu::GbHct>(s, s.size(37), 0.25);
}
} // namespace
