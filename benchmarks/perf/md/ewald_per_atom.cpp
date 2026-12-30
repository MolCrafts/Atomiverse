/// @brief Direct Ewald site energies and virials on 50,000 disordered ions at 0.04/Å³.
/// atv_perf run --case md.ewald-per-atom-cpu --threads 1 --warmup 1 --repeats 1 (five alternating samples)
/// LAMMPS 2025.7.22.4.0 run 0, pe/atom and stress/atom NULL kspace, metal,
/// gewald 0.3, kmax/ewald 36 36 36, half list, skin 0.5, sorting off. One thread on AMD EPYC 9655.
/// Best of five warm runs including output retrieval for Python Evaluate.run (3.98564 s)
/// and LAMMPS lepton/coul 10 ewald with qi*qj*erfc(0.3*r)/r (34.5096 s). Native atv_perf took 3.69443 s.
#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/ewald_columns.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "ewald_electrolyte.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.ewald-per-atom-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Ewald energy, force and site energies and virials",
                  {"bulk"}})
{
    using namespace electrolyte;
    cpu::Frame frame(n);
    populate(frame);
    cpu::Evaluate eval;
    eval.set_units("metal");
    cpu::NeighborList<> list{10., .5};
    list.set_atom_sort(1, std::nullopt, false);
    eval.set_neighbor(std::move(list));
    eval.set_evaluator(cpu::CoulLong{alpha, 10.});
    eval.set_evaluator(cpu::KSpaceEwald{alpha, accuracy, true});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("ions", n, "atoms");
    // LAMMPS 2025.7.22.4.0, the cell above with dielectric 14.399645/14.399645478487878.
    // Sum pe/atom kspace and -stress/atom NULL kspace divided by 1602176.5.
    constexpr std::array<double, 7> reference{-114401.56320112753, -3427.4144315691697, -4524.970683055661,
                                              -8655.554396413636,  -510.3779075235517,  -293.6774652583599,
                                              -844.2099203422987};
    for (std::size_t d = 0; d < reference.size(); ++d)
    {
        const auto values = frame.span(cpu::kAtomEwald[d]);
        double total = 0.;
        for (int i = 0; i < n; ++i)
            total += values[i];
        s.check_oracle(cpu::kAtomEwald[d].key, total, reference[d], 0., 1e-8, "eV", "LAMMPS 2025.7.22.4.0");
    }
}
} // namespace
