#include "am1_charge.h"

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.am1-charge-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Fresh AM1 singlet ion forces at 32 orbitals",
                  {"tetramethylammonium", "cyanopropanoate"},
                  0.03,
                  1e-5})
{
    am1_charge::measure<ATV::cpu::semiempirical::AM1>(s);
}
} // namespace
