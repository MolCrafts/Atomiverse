/// @brief A fresh capped molecular RHF solve and periodic ONIOM correction.
/// atv_perf run --case multiscale.qmmm-oniom-cpu --size 27 --threads 2 --warmup 1 --repeats 1
/// 50,391 atoms, 80 QM + one cap (189 AOs), 9 Å cutoff. Fresh RHF/STO-3G, MINAO,
/// 1e-11 Eh, residual 1e-8, 100 cycles. Energy and forces, two threads, AMD EPYC 9655.
/// Five warm pairs per comparison, alternating with PySCF 2.15.1 + OpenMM 8.6.1.dev-b399af4
/// CPU (both periodic sums with offsets). Best times for each program in its own series.
/// Native (a32b44879) took 29.1210 s and the reference took 68.3730 s.
/// Python Evaluate.run (a14f7e2c0) took 28.3519 s and the reference took 61.1955 s.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"multiscale.qmmm-oniom-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic LJ and Coulomb with a capped RHF/STO-3G cluster",
                  {"water"}})
{
    const int waters = s.size(27);
    if (waters < 1 || waters > 45)
        throw UsageError("Choose 1 to 45 waters for the five layers in the solvent cavity");
    constexpr double cutoff = 9.;
    constexpr double edge = 37 * 3.64;
    Mat3 cell = Mat3::diagonal(edge, edge, edge);
    cell(0, 1) = 3;
    cell(0, 2) = -2;
    cell(1, 2) = 2;
    const int qm = 3 * waters - 1;
    std::vector<Vec3> xyz;
    // Replace the outer H of the final water by a carbon across the cut.
    // The link at 0.709 of the O-C vector restores the original OH distance.
    for (int w = 0; w < waters; ++w)
    {
        const int layer = w / 9;
        const Vec3 o{3.1 * (w % 3 - 1) + .21 + .013 * w, 3.2 * (w / 3 % 3 - 1) + .019 * w,
                     3.3 * (layer - 2) + .007 * w};
        xyz.push_back(o);
        xyz.push_back(o + Vec3{.7572, 0., .5865});
        const double g = w == waters - 1 ? .709 : 1.;
        xyz.push_back(o + Vec3{-.7572 / g, 0., .5865 / g});
    }
    // A 7 x 7 x 7 cavity separates the cluster from the liquid-density bath.
    for (int i = -18; i <= 18; ++i)
    {
        for (int j = -18; j <= 18; ++j)
        {
            for (int k = -18; k <= 18; ++k)
            {
                if (std::max({std::abs(i), std::abs(j), std::abs(k)}) > 3)
                    xyz.push_back(cell * Vec3{i / 37., j / 37., k / 37.});
            }
        }
    }
    const int n = static_cast<int>(xyz.size());
    double energy = 0;
    double residual = 0;
    auto run = [&] {
        cpu::Frame frame(n);
        frame.box = cpu::Box(cell);
        frame.block("atoms").insert("qm",
                                    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        for (int i = 0; i < n; ++i)
        {
            const int type = i > qm ? 4 : i == qm ? 3 : i % 3 == 0 ? 2 : 1;
            constexpr int species[] = {1, 8, 6, 18};
            constexpr double masses[] = {1.008, 15.999, 12.011, 39.948};
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = type;
            frame.span(kAtom_atomic_number)[i] = species[type - 1];
            frame.span(kAtom_mass)[i] = masses[type - 1];
            frame.span(cpu::kAtomQm)[i] = static_cast<int>(i < qm);
            frame.span(kAtom_charge)[i] = i > qm ? (i % 2 ? -.04 : .04) : (i % 3 == 0 ? -.48 : .24);
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
        frame.rebuild_tag_index(0, n);
        frame.add_bond(qm - 1, qm + 1, 1);
        cpu::QmmmOniom term({{1, 1, .006, .68}, {2, 2, .011, .92}, {3, 3, .009, 1.12}, {4, 4, .0104, 3.4}}, cutoff,
                            true);
        cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, 0, 1e-11, 100};
        rhf.set_convergence(1e-11, 1e-8);
        term.set_evaluator_ref(rhf);
        cpu::Evaluate driver;
        driver.set_units("metal");
        driver.set_evaluator(std::move(term));
        driver.set_neighbor(cpu::NeighborList<>{cutoff, .3});
        driver.build();
        driver.run(frame);
        energy = frame.meta.get(kEnergy);
        if (!std::isfinite(energy))
            throw std::runtime_error("Nonfinite ONIOM energy");
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double sum = 0;
            for (int i = 0; i < n; ++i)
                sum += frame.span(key)[i];
            if (!std::isfinite(sum))
                throw std::runtime_error("Nonfinite ONIOM net force");
            residual = std::max(residual, std::abs(sum));
        }
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.metric("atoms", n, "count");
    s.metric("qm_atoms", qm, "count");
    s.metric("energy", energy, "eV");
    s.check_invariant("net_force", residual, 1e-7, "eV/A", "Each link force is fully distributed to its endpoints");
}
} // namespace
