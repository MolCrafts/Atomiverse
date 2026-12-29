#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "gfn1_formamide.h"
#include "gfn1_polyene.h"
namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn1-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on formamide clusters or a polyene",
                  {"formamide", "polyene"},
                  0.03,
                  1e-5})
{
    if (s.variant() == "polyene")
    {
        gfn1_polyene(s);
    }
    else
    {
        gfn1_formamide<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN1>(s);
    }
}
} // namespace
