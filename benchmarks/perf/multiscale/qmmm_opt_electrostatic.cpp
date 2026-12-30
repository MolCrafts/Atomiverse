/// @brief Fixed-cell optimization of a capped water cluster with a mobile MM partner.
/// atv_perf run --case multiscale.qmmm-opt-electrostatic-cpu --size 8 --threads 1
/// AMD EPYC 9655, 23 QM atoms + one cap, 10 MM atoms, 56 basis functions.
/// Best of five alternating pairs after warm-up, PySCF 2.15.1 + OpenMM 8.6.1.dev-b399af4.
/// Native 78.879 s vs 103.638 s. Separate Minimize.run(frame, 100) comparison
/// on one thread, 87.610 s vs 98.103 s. Both took 21 steps and 30 trials.
#include <algorithm>
#include <cmath>

#include "../core/perf.h"
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/scf/methods.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.qmmm-opt-electrostatic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF/STO-3G electrostatic embedding with projected L-BFGS",
                  {"water"}})
{
    const int waters = s.size(8);
    if (waters < 1)
        throw UsageError("size must be a positive water count");
    const int partner = 3 * waters - 1;
    const int atoms = partner + 2 + waters;
    BigInt steps = 0;
    double force = 0;
    double energy = 0;
    bool converged = false;
    auto run = [&] {
        cpu::Frame f(atoms);
        f.block("atoms").insert("qm", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        auto place = [&](int i, int number, double x, double y, double z, double charge) {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = 1;
            f.span(kAtom_atomic_number)[i] = number;
            f.span(kAtom_charge)[i] = charge;
            f.span(kAtom_x)[i] = x;
            f.span(kAtom_y)[i] = y;
            f.span(kAtom_z)[i] = z;
            f.span(cpu::kAtomQm)[i] = i < partner;
            f.span(ATV::minimizer::kAtomFixed)[i] = i != partner;
        };
        int row = 0;
        for (int i = 0; i < waters; ++i)
        {
            const double x = -3.3 * (i % 3);
            const int layer = i / 3;
            const double z = 3.3 * layer;
            place(row++, 8, x, 0, z, 0);
            place(row++, 1, x - 0.24, 0.93, z, 0);
            if (i > 0)
                place(row++, 1, x + 0.96, 0, z, 0);
            place(partner + 2 + i, 1, x, -3.1, z, i % 2 ? -0.1 : 0.1);
        }
        // The cut bond caps the first oxygen. Only the second bond has MM energy.
        place(partner, 1, 1.92, 0.06, 0.03, -0.2);
        place(partner + 1, 1, 4.95, 0, 0, 0.25);
        f.rebuild_tag_index(0, atoms);
        f.add_bond(1, partner + 1, 0);
        f.add_bond(partner + 1, partner + 2, 1);

        cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
        rhf.set_convergence(1e-11, 1e-9);
        cpu::QmmmElectrostatic term{{}, 6.0, 6.0};
        term.set_evaluator_ref(rhf);
        term.set_link_scale(0.5);
        cpu::minimizer::Minimize opt;
        opt.set_units("metal");
        opt.set_evaluator_ref(term);
        opt.set_evaluator(cpu::BondHarmonic{{0, 10}, {1.92, 2.99}});
        opt.set_neighbor(cpu::NeighborList<>{6.0, 0.3});
        opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.01, 20});
        opt.add_criterion(cpu::ForceConverged{2e-5, 1.2e-5, 1e-4, 1e-4, 1e-7});
        steps = opt.run(f, 100);
        converged = opt.converged();
        energy = f.meta.get(kEnergy);
        force = std::max({std::abs(f.span(kAtom_fx)[partner]), std::abs(f.span(kAtom_fy)[partner]),
                          std::abs(f.span(kAtom_fz)[partner])});
    };
    s.warmup(run);
    s.measure(1, "optimization", run);
    s.check_invariant("converged", converged ? 0 : 1, 0, "count", "All five stopping criteria must hold");
    s.check_invariant("mobile_force", force, 2e-5, "eV/A", "Maximum mobile Cartesian force");
    s.metric("energy", energy, "eV");
    s.metric("steps", steps, "count");
    s.metric("atoms", atoms, "count");
}
} // namespace
