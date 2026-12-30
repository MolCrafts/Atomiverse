/// @brief Fresh PBE/STO-3G mechanical embedding energy and all projected and classical forces.
/// atv_perf run --case multiscale.qmmm-mechanical-rks-cpu --size 16 --threads 1 --warmup 1 --repeats 1
/// 16 waters (47 QM atoms + one link, 112 AOs), 33 MM sites. MINAO, Fine (level 3),
/// 1e-11 Eh and 1e-8 residual, 100 cycles. AMD EPYC 9655, one thread, best of five alternating
/// warm samples. Native atv_perf took 28.8217 s and PySCF 2.15.1 (grid response) plus
/// OpenMM 8.6.1.dev-b399af4 Reference (shifted LJ and bare Coulomb) took 82.0606 s.
/// In a separate alternating run, Python Evaluate.run took 39.0120 s and the reference took 93.3380 s.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_mechanical.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/rks.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.qmmm-mechanical-rks-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Vacuum RKS with one hydrogen link and shifted LJ and Coulomb cross terms",
                  {"water"}})
{
    const int waters = s.size(16);
    if (waters < 1 || waters > 54)
        throw UsageError("Choose 1 to 54 waters for a compact cluster in the 40 Å cell");
    constexpr double g = .65;
    constexpr double cutoff = 5.;
    const int qm = 3 * waters - 1;
    double energy = 0;
    double residual = 0;
    auto run = [&] {
        cpu::Frame frame(qm + 33);
        frame.box = cpu::Box::cubic(40.);
        frame.block("atoms").insert("qm",
                                    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = 1;
            frame.span(cpu::kAtomQm)[i] = i < qm;
            const bool hydrogen = i <= qm && i % 3 != 0;
            frame.span(kAtom_atomic_number)[i] = hydrogen ? 1 : 8;
            frame.span(kAtom_mass)[i] = hydrogen ? 1.008 : 15.999;
            if (i <= qm)
            {
                // Extend the final O–H bond so its link regenerates the original hydrogen.
                const int w = i / 3;
                const int layer = w / 9;
                constexpr double dx[] = {0., .7572, -.7572};
                const double scale = i == qm ? g : 1.;
                frame.span(kAtom_x)[i] = 9. + 3.1 * (w % 3) + .013 * w + dx[i % 3] / scale;
                frame.span(kAtom_y)[i] = 9. + 3.2 * (w / 3 % 3) + .019 * w;
                frame.span(kAtom_z)[i] = 9. + 3.3 * layer + .007 * w + (hydrogen ? .5865 / scale : 0.);
                frame.span(kAtom_charge)[i] = hydrogen ? .19 : -.38;
            }
            else
            {
                const int j = i - qm - 1;
                const int layer = j / 16;
                frame.span(kAtom_x)[i] = 7.5 + 1.3 * (j % 8);
                frame.span(kAtom_y)[i] = 5.7 + 13. * (j / 8 % 2);
                frame.span(kAtom_z)[i] = 9.4 + 4.3 * layer + .09 * (j % 8);
                frame.span(kAtom_charge)[i] = j % 2 ? -.12 : .12;
            }
        }
        frame.rebuild_tag_index(0, frame.nlocal());
        frame.add_bond(qm - 1, qm + 1, 1);
        cpu::scf::RKS ks(cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE);
        ks.set_grid(cpu::scf::GridLevel::Fine);
        ks.set_init_guess(cpu::scf::InitGuess::MINAO);
        ks.set_convergence(1e-11, 1e-8);
        ks.set_max_iter(100);
        cpu::QmmmMechanical term({{1, 1, .0017, 1.24}}, cutoff);
        term.set_link_scale(g);
        term.set_evaluator_ref(ks);
        cpu::Evaluate driver;
        driver.set_units("metal");
        driver.set_evaluator(std::move(term));
        driver.set_neighbor(cpu::NeighborList<>{cutoff, .3});
        driver.build();
        driver.run(frame);
        energy = frame.meta.get(kEnergy);
        for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double sum = 0;
            for (int i = 0; i < frame.nlocal(); ++i)
                sum += frame.span(key)[i];
            if (!std::isfinite(sum))
                throw std::runtime_error("Nonfinite net force in mechanical embedding");
            residual = std::max(residual, std::abs(sum));
        }
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("qm_atoms", qm, "count");
    s.metric("mm_sites", 33, "count");
    s.metric("energy", energy, "eV");
    s.check_invariant("net_force", residual, 1e-7, "eV/A", "Link projection preserves translation invariance");
}
} // namespace
