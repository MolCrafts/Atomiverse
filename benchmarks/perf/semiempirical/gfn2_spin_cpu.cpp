#include "gfn2_alkyl.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// Neutral terminal alkyl radical, spin-polarized doublet at 0 K.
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
