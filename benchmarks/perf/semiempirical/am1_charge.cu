#include "am1_charge.h"
#include "atomiverse/cuda/semiempirical/am1.cuh"

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.am1-charge-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Fresh AM1 singlet ion forces at 32 orbitals",
                  {"tetramethylammonium", "cyanopropanoate"},
                  0.03,
                  1e-5})
{
    am1_charge::measure<ATV::cuda::semiempirical::AM1>(s);
}
} // namespace
