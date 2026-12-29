/// @brief Fresh RHF energy and all forces for a wrapped cluster in a field of point charges.
/// atv_perf run --case multiscale.qmmm-electrostatic-cpu --size 25 --threads 1
/// 75 QM atoms, 175 AOs, all 32 charges within 7 Å. Neutral singlet, MINAO, 1e-11 Eh,
/// sqrt(1e-11) residual, 100 cycles. Best of five alternating calls after warm-up on AMD EPYC 9655.
/// Atomiverse d2edc77a5 native 101.6404 s, Python Evaluate.run 100.8815 s. PySCF 2.15.1
/// add_mm_charges with image selection, RHF and analytic QM and site gradients 78.8361 s.
#include <algorithm>
#include <cmath>
#include <utility>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"
#include "atomiverse/cpu/multiscale/qmmm_electrostatic.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.qmmm-electrostatic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Electrostatically embedded RHF/STO-3G energy and QM and MM forces",
                  {"water"}})
{
    // Three waters across each layer in x and y, with small offsets to break symmetry.
    const int waters = s.size(25);
    if (waters < 1 || waters > 45)
        throw UsageError("Choose 1 to 45 waters for a compact cluster in the 32 Å cell");
    constexpr double edge = 32.;
    constexpr double cutoff = 7.;
    constexpr int sites = 32;
    const int qm = 3 * waters;
    double energy = 0;
    double residual = 0;
    int selected = 0;
    auto run = [&] {
        cpu::Frame frame(qm + sites);
        frame.box = cpu::Box::cubic(edge);
        frame.block("atoms").insert("qm",
                                    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = 1;
            frame.span(cpu::kAtomQm)[i] = i < qm;
            const bool hydrogen = i < qm && i % 3 != 0;
            frame.span(kAtom_atomic_number)[i] = hydrogen ? 1 : 8;
            frame.span(kAtom_mass)[i] = hydrogen ? 1.008 : 15.999;
            if (i < qm)
            {
                const int w = i / 3;
                const int layer = w / 9;
                constexpr double dx[] = {0., .7572, -.7572};
                frame.span(kAtom_x)[i] = 3.1 * (w % 3 - 1) + .21 + .013 * w + dx[i % 3];
                frame.span(kAtom_y)[i] = 13. + 3.2 * (w / 3 % 3) + .019 * w;
                frame.span(kAtom_z)[i] = 12. + 3.3 * layer + .007 * w + (hydrogen ? .5865 : 0.);
                frame.span(kAtom_charge)[i] = 0.;
            }
            else
            {
                const int j = i - qm;
                const int layer = j / 16;
                frame.span(kAtom_x)[i] = 1.3 * (j % 8 - 3.5);
                frame.span(kAtom_y)[i] = 9.5 + 13. * (j / 8 % 2);
                frame.span(kAtom_z)[i] = 12.4 + 4.3 * layer + .09 * (j % 8);
                frame.span(kAtom_charge)[i] = j % 2 ? -.12 : .12;
            }
            if (frame.span(kAtom_x)[i] < 0.)
                frame.span(kAtom_x)[i] += edge;
        }

        cpu::QmmmElectrostatic term({}, cutoff, cutoff);
        term.set_evaluator(cpu::scf::RHF{cpu::scf::BasisSet::STO3G, 0, 1e-11, 100});
        cpu::Evaluate driver;
        driver.set_units("metal");
        driver.set_evaluator(std::move(term));
        driver.set_neighbor(cpu::NeighborList<>{cutoff, .3});
        driver.build();
        driver.run(frame);
        energy = frame.meta.get(kEnergy);
        selected = 0;
        const auto is_qm = frame.span(cpu::kAtomQm);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            if (is_qm[i])
                continue;
            if (frame.span(kAtom_fx)[i] != 0. || frame.span(kAtom_fy)[i] != 0. || frame.span(kAtom_fz)[i] != 0.)
                ++selected;
        }
        for (const auto& key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double sum = 0;
            for (int i = 0; i < frame.nlocal(); ++i)
                sum += frame.span(key)[i];
            residual = std::max(residual, std::abs(sum));
        }
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("qm_atoms", qm, "count");
    s.metric("mm_sites", sites, "count");
    s.metric("sites_with_force", selected, "count");
    s.metric("energy", energy, "eV");
    s.check_invariant("net_force", residual, 1e-7, "eV/A", "The embedded molecule and its sites translate together");
}
} // namespace
