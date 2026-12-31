#include "sw_liquid.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s,
              {"md.sw-cpu", Backend::cpu, Scope::warm_e2e, "Stillinger-Weber silicon at liquid density", {"periodic"}})
{
    time_sw_liquid(s, cpu::StillingerWeber{cpu::SWPotential{molrs::Element::Si, "stillinger-weber"}});
}
} // namespace
