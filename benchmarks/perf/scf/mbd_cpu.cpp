// atv_perf run --case scf.mbd-cpu --size 420 --threads 1 --warmup 1 --repeats 1
// 420 parallel waters (1260 atoms), 4 Å apart, fixed ratios, beta=0.83, a=6, 15 nodes.
// AMD EPYC 9655, one busy thread, best of five alternating samples after warm-up.
// Native 5.90846 s, Python MBD.calc_energy with setup and screened_alpha 5.38452 s,
// libMBD 0.16.0 cmbd_mbd_scs_energy with setup and screened output 46.29224 s.
#include "atomiverse/cpu/scf/mbd.h"
#include "water_chain.h"

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.mbd-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Isolated MBD@rsSCS energy and screened polarizabilities on a water chain",
                  {"pbe"},
                  0.03,
                  1e-4})
{
    const int waters = s.size(420);
    if (waters < 1)
        throw UsageError("--size must be positive");
    auto frame = water_chain::make(waters);
    frame.box = {};
    frame.block("atoms").insert(ATV::cpu::kAtomHirshfeldRatio.key, ATV::cpu::kHirshfeldRatioColumn);
    const auto ratios = frame.span(ATV::cpu::kAtomHirshfeldRatio);
    // The first OHH of the molecular TS dimer, fixed for each monomer.
    constexpr double volume[]{.28265308500306546, .38946966823297374, .3441629368290025};
    for (int i = 0; i < frame.nlocal(); ++i)
        ratios[i] = volume[i % 3];
    ATV::cpu::scf::MBD model;
    double energy = 0.0;
    auto evaluate = [&] { energy = model.calc_energy(frame); };
    s.warmup(evaluate);
    s.measure(1, "call", evaluate);
    if (!std::isfinite(energy) || energy >= 0 ||
        model.screened_alpha().size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("Invalid MBD result");
    for (double value : model.screened_alpha())
    {
        if (!std::isfinite(value) || value <= 0)
            throw std::runtime_error("Invalid MBD polarizability");
    }
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", energy, "Ha");
}
} // namespace
