#include "atomiverse/cpu/potentials/gb_hct.h"
#include "gb_lattice.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case md.gb-hct-cpu --size 37 --threads 1 --json md.gb-hct-cpu.json
// 50,653 atoms, periodic 111 Å cube, 10 Å cutoff, 0.5 Å skin. One thread on AMD EPYC 9655.
// Five warm invocations alternating with OpenMM 8.6.1.dev-b399af4 CPU GBSAHCTForce
// getState(energy, forces), same lattice and Coulomb constant. Best times in seconds
// were 0.247018 native and 1.033591 reference, 0.286442 Python Evaluate and 1.340630 reference.
ATV_PERF_CASE(
    s, {"md.gb-hct-cpu", Backend::cpu, Scope::warm_e2e, "HCT with ACE on a periodic charged lattice", {"periodic"}})
{
    gb_lattice<cpu::GbHct>(s, s.size(37));
}
} // namespace
