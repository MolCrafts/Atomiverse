#include "../core/perf.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/units/frame.h"

#include <array>
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.interphase-rotation-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "NVT concerted rotation of equal numbers of loops and ties",
                  {"polymer"}})
{
    constexpr int strands = 6250;
    const std::array<Vec3, 8> points{
        {{4, 4, 4}, {5, 4, 4}, {5, 5, 4.125}, {6, 5, 4}, {6, 6, 4}, {6, 6, 5}, {7, 6, 5}, {7, 7, 5}}};
    cpu::Frame frame(8 * strands);
    frame.box = cpu::Box::cubic(160);
    units::annotate(frame, "lj");
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int j = i / 8;
        const int k = i % 8;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = points[k].x() + 6 * (j % 25);
        frame.span(kAtom_y)[i] = points[k].y() + 6 * (j / 25 % 25);
        frame.span(kAtom_z)[i] = points[k].z() + 6 * (j / 625);
        frame.span(cpu::kAtomGroupMask)[i] = k < 2 ? 1 : (k < 6 ? 0 : 1 + j % 2);
    }
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int i = 0; i < frame.nlocal(); ++i)
        if (i % 8 != 7)
            frame.add_bond(i, i + 1, 0);
    frame.build_special_list();
    const cpu::Frame initial(frame);
    cpu::mc::MC chain(1., 191);
    chain.set_units("lj");
    chain.set_evaluator(cpu::BondHarmonic{{.75}, {1.}});
    chain.set_mover(cpu::mc::InterphaseRotationMove{.35});
    chain.build();
    const auto steps = s.steps(100);
    chain.run(frame, 0);
    auto run = [&] { chain.run(frame, steps); };
    s.warmup(run);
    s.measure({.units = static_cast<double>(steps),
               .unit = "trial",
               .run = run,
               .reset = {},
               .subtract = {},
               .recorded = {}});
    double frozen = 0, mobile = 0;
    for (int i = 0; i < frame.nlocal(); ++i)
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            auto& distance = initial.span(cpu::kAtomGroupMask)[i] ? frozen : mobile;
            distance = std::max(distance, std::abs(frame.span(key)[i] - initial.span(key)[i]));
        }
    const double stretch = std::sqrt(65. / 64.) - 1;
    s.metric("atoms", frame.nlocal(), "count");
    s.check_invariant("mobile", mobile > 0 ? 0 : 1, 0, "flag", "Mobile beads moved");
    s.check_invariant("stems", frozen, 0, "lj", "Frozen coordinates");
    s.check_invariant("energy", std::abs(chain.current_energy() - strands * 1.5 * stretch * stretch), 1e-10, "lj",
                      "Two stretched bonds per chain");
}
} // namespace
