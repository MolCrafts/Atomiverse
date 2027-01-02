#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "gfn1_field.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn1-field-cuda --size 136 --threads 1
// H-(Gly)136-OH, 0 K, F = (0, 0.001, 0) atomic units, maximum shell residual
// 1e-8 e. Median of five calls after one warm-up: 12.83 s on a GeForce RTX
// 5090. Best of two Python force calls on one AMD EPYC 9655 thread took
// 29.822 s. tblite 0.8.0 took 44.845 s on that CPU at accuracy 5e-4 (1e-8 e
// RMS).
ATV_PERF_CASE(s, {"semiempirical.gfn1-field-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "GFN1 analytic forces in a static field on polyglycine, size in residues",
                  {"peptide"},
                  0.03,
                  1e-5})
{
    gfn1_field<ATV::cuda::semiempirical::GFN1>(s);
}
} // namespace
