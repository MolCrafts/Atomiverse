#include "atomiverse/cuda/planewave/pw.cuh"
#include "ts.h"
namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"pw.si-ts-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "CUDA plane-wave PBE with TS on diamond silicon",
                  {"pbe-ts"},
                  0.03,
                  1e-3})
{
    pw_si::measure_ts<ATV::cuda::pw::PW>(s, "pw.si-ts-cuda");
}
} // namespace
