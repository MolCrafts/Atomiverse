/// @brief Repeated point-charge equilibration on replicated H2CO cells.
#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/units/frame.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.qeq-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Point QEq and coul/cut on a cubic array of H2CO cells",
                  {"fixed"}})
{
    const int side = s.size(1);
    if (side < 1 || side > 8)
        throw UsageError("QEq needs 1 to 8 cells per side");
    const BigInt steps = s.steps(side == 1 ? 1000 : 10);
    cpu::Frame f(4 * side * side * side);
    f.box = cpu::Box::cubic(40. * side);
    constexpr double x[] = {20, 20, 20.943, 19.057};
    constexpr double z[] = {20, 21.205, 19.412, 19.412};
    constexpr double mass[] = {12.011, 15.999, 1.008, 1.008};
    for (int i = 0; i < f.nlocal(); ++i)
    {
        const int a = i % 4;
        const int cell = i / 4;
        const int layer = cell / side / side;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = a < 2 ? a + 1 : 3;
        f.span(kAtom_mass)[i] = mass[a];
        f.span(kAtom_charge)[i] = 0;
        f.span(kAtom_x)[i] = x[a] + 40 * (cell % side);
        f.span(kAtom_y)[i] = 20 + 40 * (cell / side % side);
        f.span(kAtom_z)[i] = z[a] + 40 * layer;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    const double k = units::from_style("metal").coulomb_constant();
    cpu::md::QEq qeq(10);
    qeq.set_type(1, k * 5.343, k * 10.126);
    qeq.set_type(2, k * 8.741, k * 13.364);
    qeq.set_type(3, k * 4.528, k * 13.8904);
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::md::NeighborList<>{10, 2});
    sim.set_integrator(cpu::md::VelocityVerlet{0});
    sim.set_evaluator(cpu::PairCoulCut{10});
    sim.on(md::Phase::pre_force).add_ref(qeq, -50);
    s.instrument(sim);
    sim.build();
    sim.run(f, 0);
    auto advance = [&] { sim.run(f, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(sim);
    s.check_invariant("neutrality", qeq.net_charge(), 1e-12, "e", "Constrained total charge");
    s.metric("objective", qeq.qeq_energy(), "eV");
}
} // namespace

#include "atomiverse/cpu/potentials/pair_coul_soft.h"
namespace backend = ATV::cpu;
using QEqList = ATV::cpu::md::NeighborList<>;
constexpr auto qeq_backend = atv_perf::Backend::cpu;
#include "qeq_bulk.h"
