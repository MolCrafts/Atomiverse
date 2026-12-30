/// @brief A methyl radical solvated by QM waters and a row of fixed MM waters.
/// --size N gives CH3 and N-1 QM waters (neutral doublet) and 3N MM sites.
/// Each sample starts from MINAO and includes the full list, SCF and all forces.
/// atv_perf run --case multiscale.uhf-qmmm-cpu --threads 1 --size 16
/// atv_perf run --case multiscale.uks-qmmm-cpu --threads 1 --size 10
/// Best of five warm evaluations alternating with PySCF 2.15.1 on AMD EPYC 9655,
/// one thread each, 6-31G, MINAO, SCF thresholds 1e-11 and 1e-8, PBE grid response.
/// UHF (N=16, 49 QM atoms, 48 sites) took 19.5789 s vs 63.5714 s.
/// PBE UKS (N=10, 31 QM atoms, 30 sites) took 13.1405 s vs 62.8964 s.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/methods.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

void embedded_cluster(Session& s, bool pbe)
{
    const int fragments = s.size(4);
    if (fragments < 1 || fragments > std::numeric_limits<int>::max() / 15)
        throw UsageError("--size must give a positive fragment count fitting the basis dimension");
    double energy = 0;
    double imbalance = 0;
    auto run = [&] {
        cpu::Frame frame(6 * fragments + 1);
        frame.blocks.at("atoms").insert(
            "qm", cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        // Bohr. Place each fixed solvent molecule within 5 Å of its QM partner.
        const int nqm = 3 * fragments + 1;
        auto atom = [&](int i, int number, double x, double y, double z, double charge) {
            frame.span(cpu::kAtomQm)[i] = i < nqm;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = 1;
            frame.span(kAtom_atomic_number)[i] = number;
            frame.span(kAtom_charge)[i] = charge;
            frame.span(kAtom_x)[i] = x * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = y * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = z * units::kBohrInAngstrom;
        };
        atom(0, 6, 0., 0., 0., 0.);
        atom(1, 1, 1.77, 1.02, 0., 0.);
        atom(2, 1, -1.77, 1.02, 0., 0.);
        atom(nqm - 1, 1, 0., -2.04, 0., 0.);
        for (int m = 0; m < fragments; ++m)
        {
            const double x = 7. * m;
            if (m > 0)
            {
                const double y = 0.22 * (m % 2);
                atom(3 * m, 8, x, y, 0., 0.);
                atom(3 * m + 1, 1, x + 1.43, y + 1.10, 0.08, 0.);
                atom(3 * m + 2, 1, x - 1.36, y + 1.16, -0.12, 0.);
            }
            const double z = 6.9 - 2. / (m + 1);
            const int j = nqm + 3 * m;
            atom(j, 8, x + 0.5, 0.8, z, -0.834);
            atom(j + 1, 1, x + 1.93, 0.88, z + 1.10, 0.417);
            atom(j + 2, 1, x - 0.86, 0.68, z + 1.16, 0.417);
        }
        auto evaluate = [&](auto& engine) {
            engine.set_init_guess(cpu::scf::InitGuess::MINAO);
            engine.set_convergence(1e-11, 1e-8);
            engine.set_max_iter(100);
            engine.set_diis(8, 1);
            engine.set_damping(0.);
            if (s.threads() > 0)
                engine.set_threads(s.threads());
            cpu::QmmmElectrostatic term{{}, 5., 5.};
            term.set_evaluator_ref(engine);
            cpu::Evaluate driver;
            driver.set_units("metal");
            driver.set_neighbor(cpu::NeighborList<>{5., .3});
            driver.set_evaluator_ref(term);
            driver.run(frame);
        };
        const int alpha = 5 * fragments;
        if (pbe)
        {
            cpu::scf::UKS engine{cpu::scf::BasisSet::Pople631G, alpha, alpha - 1, cpu::xc::XCType::PBE};
            engine.set_grid(cpu::scf::GridLevel::Fine);
            evaluate(engine);
        }
        else
        {
            cpu::scf::UHF engine{cpu::scf::BasisSet::Pople631G, alpha, alpha - 1};
            evaluate(engine);
        }
        energy = frame.meta.get(kEnergy) * units::kEvInHartree;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            const auto forces = frame.span(key);
            double sum = 0;
            for (int i = 0; i < frame.nlocal(); ++i)
                sum += forces[i];
            if (!std::isfinite(sum))
                throw std::runtime_error("Nonfinite embedded forces");
            imbalance = std::max(imbalance, std::abs(sum));
        }
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("energy", energy, "Eh");
    // PySCF 2.15.1, geometry above, point charges, MINAO, PBE level 3 with grid response.
    if (fragments == 4)
    {
        s.check_oracle("energy", energy, pbe ? -268.639922034133 : -267.478716765216, 1e-8, 0., "Eh",
                       "PySCF 2.15.1 embedded SCF total, energy tolerance 1e-11, orbital gradient 1e-8");
    }
    s.metric("qm_atoms", 3 * fragments + 1, "count");
    s.metric("basis_functions", 13 * fragments + 2, "count");
    s.metric("mm_sites", 3 * fragments, "count");
    s.check_invariant("net_force", imbalance * units::kEvPerAngstromInHartreePerBohr, 1e-6, "Eh/bohr",
                      "Translating the QM atoms and all sources together preserves the energy");
}

ATV_PERF_CASE(
    s, {"multiscale.uhf-qmmm-cpu", Backend::cpu, Scope::warm_e2e, "Embedded UHF energy and QM/MM forces", {"6-31g"}})
{
    embedded_cluster(s, false);
}

ATV_PERF_CASE(
    s,
    {"multiscale.uks-qmmm-cpu", Backend::cpu, Scope::warm_e2e, "Embedded PBE UKS energy and QM/MM forces", {"6-31g"}})
{
    embedded_cluster(s, true);
}
} // namespace
