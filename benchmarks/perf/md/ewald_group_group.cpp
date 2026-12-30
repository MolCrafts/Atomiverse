/// @brief Direct Ewald interaction on a disordered bulk electrolyte.
/// atv_perf run --case md.ewald-group-group-cpu --threads 1 --warmup 1 --repeats 5
/// Compare with LAMMPS 2025.7.22.4.0 group/group pair yes kspace yes boundary yes,
/// coul/long 10, table 0, gewald 0.3, kmax/ewald 36 36 36, half list and skin 0.5.
/// Each query uses a fresh compute after run 0. Evaluate includes list and phase setup.
#include "atomiverse/cpu/longrange/ewald_group_group.h"
#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

#include "ewald_electrolyte.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.ewald-group-group-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Ewald energy and force between overlapping groups",
                  {"bulk"}})
{
    using namespace electrolyte;
    cpu::Frame frame(n);
    populate(frame);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < n; ++i)
        frame.span(cpu::kAtomGroupMask)[i] = (i / 2) % 4;
    cpu::Evaluate eval;
    eval.set_units("metal");
    cpu::NeighborList<> list{10., .5};
    list.set_atom_sort(1, std::nullopt, false);
    eval.set_neighbor(std::move(list));
    eval.set_observer(cpu::EwaldGroupGroup{alpha, 10., accuracy, true, cpu::EwaldGroupGroup::Screening::as26});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("ions", n, "atoms");
    const double energy = frame.meta.get(kEwaldGroupEnergy);
    const auto force = frame.meta.get(kEwaldGroupForce);
    auto mask = frame.span(cpu::kAtomGroupMask);
    for (int i = 0; i < n; ++i)
        mask[i] = ((mask[i] & 1) << 1) | ((mask[i] & 2) >> 1);
    eval.run(frame);
    s.check_invariant("exchange_energy", frame.meta.get(kEwaldGroupEnergy) - energy, 1e-8 * std::abs(energy), "eV",
                      "Group exchange preserves energy");
    for (int d = 0; d < 3; ++d)
    {
        s.check_invariant(std::string("exchange_f") + "xyz"[d], frame.meta.get(kEwaldGroupForce)[d] + force[d],
                          1e-8 * std::abs(force[d]), "eV/Angstrom", "Group exchange reverses net force");
    }
}
} // namespace
