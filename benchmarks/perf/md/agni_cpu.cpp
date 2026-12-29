#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>

#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/io/lammps_data.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/agni.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.agni-cpu", Backend::cpu, Scope::warm_e2e, "Elemental AGNI on periodic liquid Al", {"periodic"}})
{
    auto frame = cpu::load_lammps_data(s.param("input", "liquid.data"), "metal");
    frame.insert_field(AtomFieldId::atomic_number);
    std::fill_n(frame.span(kAtom_atomic_number).data(), frame.nlocal(), 13);
    std::ifstream file(s.param("model", "Al_Batra_2019.agni"));
    if (!file)
    {
        throw UsageError("supply the fitted Al table with --param model=PATH");
    }
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    cpu::AGNI term(text, {{13, "Al"}});
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), 0.3});
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "atoms");
    BigInt nonfinite = 0;
    for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto force = frame.span(key);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (!std::isfinite(force[i]))
            {
                ++nonfinite;
            }
        }
    }
    s.check_invariant("nonfinite", static_cast<double>(nonfinite), 0, "components",
                      "Every predicted Cartesian force is finite");
    // The data reader assigns tag zero to the first input row.
    const auto tags = frame.span(kAtom_tag);
    const auto* first = std::find(tags.data(), tags.data() + frame.nlocal(), 0);
    if (first == tags.data() + frame.nlocal())
    {
        throw std::runtime_error("missing first Al tag");
    }
    s.check_oracle("fx", frame.span(kAtom_fx)[static_cast<std::size_t>(first - tags.data())],
                   s.param_number("fx", -0.4502751880760142), 0, 1e-8, "eV/angstrom",
                   "LAMMPS 22 Jul 2025 Update 4, pair_style agni, run 0, first Al atom");
}
} // namespace
