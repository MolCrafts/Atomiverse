#include "gfn2_alkyl.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-spin-cpu --size 416 --threads 1 --warmup 0 --repeats 1
// C416H833 (1249 atoms), neutral doublet at 0 K, tol 2e-9, max-iter 500.
// tblite 0.8.0 GFN2-xTB singlepoint, uhf 1, spin-polarization 1, accuracy 1e-4.
// AMD EPYC 9655, one thread, best of five alternating calls after one warm-up each.
// Atomiverse 30.6684 s, tblite 57.7563 s.
ATV_PERF_CASE(s, {"semiempirical.gfn2-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Spin-polarized GFN2 radical forces, size in carbons",
                  {"alkyl"},
                  0.03,
                  1e-5})
{
    alkyl_forces(s, 1.);
}
} // namespace
