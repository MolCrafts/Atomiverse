/// @file benchmarks/perf/scf/almo_eda_cpu.cpp
/// @brief RHF/STO-3G energy decomposition of two offset water layers.
// atv_perf run --case scf.almo-eda-cpu --threads 1 --warmup 1 --repeats 1
// Two layers of 12 waters, 72 atoms, AMD EPYC 9655, one thread each, best of five alternating calls.
// Native 11.3468 s, PySCF 2.15.1 RHF/J/K with SciPy 1.18.1 projected diagonalization 36.7218 s.
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/scf/almo_eda.h"
#include "perf.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.almo-eda-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "ALMO interaction between two layers of 12 waters, RHF/STO-3G",
                  {"default"},
                  0.03,
                  1e-4})
{
    constexpr int waters = 12;
    cpu::Frame frame(6 * waters);
    frame.box = cpu::Box::cubic(30.);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    constexpr double x[] = {0., .9572, -.239987};
    constexpr double y[] = {0., 0., .927297};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int layer = i / (3 * waters);
        const int water = i / 3 % waters;
        const int row = water / 4;
        const int atom = i % 3;
        frame.span(kAtom_atomic_number)[i] = atom == 0 ? 8 : 1;
        frame.span(kAtom_mass)[i] = atom == 0 ? 15.999 : 1.008;
        frame.span(kAtom_x)[i] = x[atom] + 3.4 * (water % 4) + .25 * layer;
        frame.span(kAtom_y)[i] = y[atom] + 3.4 * row + .31 * layer;
        frame.span(kAtom_z)[i] = 3.1 * layer;
        frame.span(cpu::kAtomGroupMask)[i] = layer + 1;
    }

    cpu::scf::AlmoEDAResult result{};
    const auto run = [&] { result = cpu::scf::AlmoEDA(cpu::scf::BasisSet::STO3G, 1e-11, 200).calc_energy(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("iterations", result.iterations, "count");
    s.metric("residual", result.residual, "Ha");
    constexpr auto source = "PySCF 2.15.1 RHF/STO-3G J/K and SciPy 1.18.1 projected eigh, same layers, 1e-11";
    s.check_oracle("isolated", result.e0, -1799.178058009847, 1e-8, 0, "Ha", source);
    s.check_oracle("product", result.e_product, -1799.1452899413198, 1e-8, 0, "Ha", source);
    s.check_oracle("frozen", result.e_frozen, -1799.1434103302731, 1e-8, 0, "Ha", source);
    s.check_oracle("block", result.e_block, -1799.1438018080958, 1e-8, 0, "Ha", source);
    s.check_oracle("relaxed", result.e_relaxed, -1799.1454545130114, 1e-8, 0, "Ha", source);
}
} // namespace
