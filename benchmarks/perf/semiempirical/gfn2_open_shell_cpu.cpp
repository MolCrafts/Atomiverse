#include "gfn2_radical.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// Alkyl doublets, AMD EPYC 9655, one thread, best of five alternating force calls.
// atv_perf run --case semiempirical.gfn2-open-shell-cpu --size 384 --threads 1
// C384H769 native 14.7516 s, xtb 25.3516 s. C640H1281 Python
// GFN2(multiplicity=2).calc_forces 55.6323 s, xtb 100.6496 s. Both use tol 2e-9.
// xtb 6.8.0 mol.xyz --gfn 2 --chrg 0 --uhf 1 --etemp 0 --grad --acc 0.0001
// --iterations 500 --norestart --json --parallel 1
ATV_PERF_CASE(s, {"semiempirical.gfn2-open-shell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 SCC and analytic forces on a terminal alkyl radical",
                  {"alkyl"},
                  0.03,
                  1e-5})
{
    radical_forces(s, alkyl(s.size(80)), 0.);
}
} // namespace
