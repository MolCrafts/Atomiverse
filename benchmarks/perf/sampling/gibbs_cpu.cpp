#include "../core/perf.h"
#include "atomiverse/cpu/montecarlo/gibbs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case sampling.gibbs-cpu --variant volume --threads 1 --warmup 1 --repeats 5
// 28^3 + 30^3 = 48,952 atoms, density 0.8, shifted LJ (1,1,2.5), skin 0.3,
// T*=1, seed 19. Panagiotopoulos (1987) gives closed-form ratios with no runtime.
// AMD EPYC 9655, one busy thread, 100 attempts per warm batch. Volume (dv_max=64,
// probability 1) 0.723 s native (best of five), 1.024 s atv.montecarlo.Gibbs.run(a,b,100)
// (best of three, load 166–181). With 23x25x40 and 30^3 sites (50,000 atoms),
// the same Python call took 1.856 s (best of three, load 148–180).
// --variant mc (transfer only) 2.939 s native, 1.913 s Python (best of five, load 171–203).
ATV_PERF_CASE(
    s, {"sampling.gibbs-cpu", Backend::cpu, Scope::warm_e2e, "Two-box particle or volume exchange", {"mc", "volume"}})
{
    using cpu::mc::Gibbs;
    std::optional<Gibbs::VolumeExchange> volume;
    if (s.variant() == "volume")
        volume = Gibbs::VolumeExchange{64, 1};
    constexpr int sides[]{28, 30};
    std::array<cpu::Frame, 2> initial;
    int count = 0;
    const auto spacing = std::cbrt(1. / .8);
    for (int box = 0; box < 2; ++box)
    {
        const int n = sides[box];
        auto& f = initial[box];
        f = cpu::Frame(n * n * n);
        f.box = cpu::Box::cubic(n * spacing);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            f.span(kAtom_x)[i] = spacing * (.5 + i % n);
            f.span(kAtom_y)[i] = spacing * (.5 + i / n % n);
            const int layer = i / n / n;
            f.span(kAtom_z)[i] = spacing * (.5 + layer);
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_tag)[i] = ++count;
            f.span(kAtom_type)[i] = 1;
        }
    }
    constexpr BigInt batch = 100;
    auto run = [&] {
        auto boxes = initial;
        Gibbs chain(1, 19, volume);
        chain.set_units("lj");
        for (int box = 0; box < 2; ++box)
        {
            chain.set_neighbor(box, cpu::NeighborList<>{2.5, .3});
            chain.set_evaluator(box, cpu::PairLJCut{1, 1, 2.5});
        }
        chain.run(boxes[0], boxes[1], batch);
        if (volume)
        {
            const double a = boxes[0].box.volume();
            const double b = boxes[1].box.volume();
            if (!chain.accepts() || a == initial[0].box.volume() || boxes[0].nlocal() != initial[0].nlocal() ||
                boxes[1].nlocal() != initial[1].nlocal() || !(std::abs(a + b - count / .8) < 1e-6))
            {
                throw std::runtime_error("Invalid Gibbs volume exchange");
            }
        }
        if (boxes[0].nlocal() + boxes[1].nlocal() != count || chain.attempts() != batch || chain.accepts() > batch ||
            !std::isfinite(boxes[0].meta.get(kEnergy)) || !std::isfinite(boxes[1].meta.get(kEnergy)))
            throw std::runtime_error("Invalid Gibbs sample");
    };
    s.warmup(run);
    s.measure(batch, "attempt", run);
    s.metric("atoms", count, "count");
}
} // namespace
