#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "gfn1_polyene.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn0-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 free energy and forces on an all-trans polyene at 4000 K, size in double bonds",
                  {"polyene"}})
{
    const int pairs = s.size(448);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN0 model{0, 1, 4000};
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("entropy", model.last_entropy(), "k_B");
    if (pairs == 448)
    {
        s.check_oracle("free_energy", model.last_energy(), -64799.288903456436, 1e-4, 0., "eV",
                       "xtb 6.8.0 C896H898 --gfn 0 --etemp 4000 --acc 1 --grad --json");
    }
    s.check_invariant("electron_count", std::abs(model.last_electron_count() - (10. * pairs + 2)), 1e-9, "e",
                      "Four valence electrons per carbon and one per hydrogen");
}
} // namespace
