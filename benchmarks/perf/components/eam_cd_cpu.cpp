/// @brief One-site concentration-dependent EAM on a periodic Fe-Cr liquid.
// atv_perf run --case component.eam-cd-cpu --param input=liquid.data --param table=FeCr.cdeam --threads 1
// 50,000 molten Fe80Cr20 atoms, 2000 K, 0.076 atoms/angstrom^3, molecular data (Fe=1, Cr=2), 0.3 angstrom skin.
// AMD EPYC 9655, one thread, best of five alternating warm samples against LAMMPS 22 Jul 2025 update 4.
// Ten fixed-geometry energy, force and virial evaluations: EAM 0.470766 s vs eam/cd Pair 0.58574 s
// (run 10 pre no, no integrator, thermo 1). Python Evaluate.run(frame) including lists 0.0978441 s
// vs run 0 post no 0.207097 s for one evaluation of the same snapshot.
#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/io/lammps_data.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/eam.h"
#include <fstream>
#include <iterator>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.eam-cd-cpu", Backend::cpu, Scope::kernel, "One-site Fe-Cr liquid", {"periodic"}})
{
    auto frame = cpu::load_lammps_data(s.param("input", "liquid.data"), "metal");
    frame.insert_field(AtomFieldId::atomic_number);
    const auto types = frame.span(kAtom_type);
    auto numbers = frame.span(kAtom_atomic_number);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (types[i] != 0 && types[i] != 1)
        {
            throw UsageError("supply a metal data file with types 1 (Fe) and 2 (Cr)");
        }
        numbers[i] = types[i] == 0 ? 26 : 24;
    }
    std::ifstream input(s.param("table", "FeCr.cdeam"));
    if (!input)
    {
        throw UsageError("supply --param table=PATH pointing to FeCr.cdeam");
    }
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    cpu::EAM term(text, {{26, "Fe"}, {24, "Cr"}}, "cdeam");
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .3});
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, term, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "atoms");
    s.check_oracle("potential", frame.meta.get(kEnergy), s.param_number("energy", -176227.40919514524), 0, 1e-8, "eV",
                   "LAMMPS 22 Jul 2025 Update 4, pair_style eam/cd, FeCr.cdeam Fe Cr, run 0 pe");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            sum += frame.span(key)[i];
        }
        s.check_invariant(key.key, sum / frame.nlocal(), 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
