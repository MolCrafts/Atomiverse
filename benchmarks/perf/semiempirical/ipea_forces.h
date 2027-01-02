#pragma once
#include "formamide.h"
#include "nddo_water.h"

namespace atv_perf
{
// semiempirical.ipea-forces-{cpu,cuda} --variant formamide --size 32 --threads 1
// 192 atoms, 672 orbitals, neutral singlet, 300 K, 250 iterations at most.
// One AMD EPYC 9655 thread and a GeForce RTX 5090. Two alternating rounds
// after warming Evaluate, in order (wall seconds, including forces):
//                        192 atoms      384 atoms       768 atoms
//   Evaluate CPU       0.5746  0.5825   4.084  4.112    36.92  36.87
//   xtb 6.8.0          0.9396  0.8634   4.385  4.272   105.87 106.50
//   Evaluate CUDA      0.2452  0.2457   3.692  3.694    42.91  42.91
//   tblite 0.8.0       0.9965  0.9898   6.089  6.052    49.14  49.15
// Time run(frame) on a fresh driver with full molecular neighbors.
// xtb --gfn 1 --grad --norestart --parallel 1 --acc 0.01 --etemp 300
// --iterations 250 uses param_ipea-xtb.txt as param_gfn1-xtb.txt in
// XTBPATH (check the IPEA banner). Time the command including gradient I/O.
// Time IPEA1-xTB Calculator construction and singlepoint at accuracy 0.01
// in tblite. The SCC thresholds are 1e-8 Hartree and 2e-7 e (maximum
// shell residual here, RMS in xtb). Both backends took 17, 21 and 26
// iterations for --size 32, 64 and 128. Maximum CPU to CUDA force
// difference below 2.2e-11 eV/Angstrom. At 768 atoms the forces agree
// with both references within 3.6e-5 eV/Angstrom but the maximum charge
// differences exceed 2e-6 e (xtb 2.52e-6 e, tblite 3.03e-6 e).
// A separate check with 2e-9 e maximum shell residual and reference
// accuracy 0.001 reduces these differences to 2.40e-7 e and 1.21e-6 e
// or less. A global RMS threshold does not bound individual charges
// as tightly on large clusters.
// The gap narrows as the layers stack. At 384 atoms, 14 thermal Jacobi
// solves take 2.37 s. CUDA clears twice the CPU speed only at 192 atoms.

// One molecule per 6 Angstrom grid point, four across each layer.
inline ATV::cpu::Frame formamide_cluster(int copies)
{
    using namespace ATV;
    using namespace formamide;
    cpu::Frame frame(6 * copies);
    frame.box = cpu::Box::cubic(120. + 24. * (copies / 16));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int k = i / 6;
        frame.span(kAtom_atomic_number)[i] = z[i % 6];
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1.;
        frame.span(kAtom_x)[i] = xyz[i % 6][0] + 4. + 6. * (k % 4);
        frame.span(kAtom_y)[i] = xyz[i % 6][1] + 4. + 6. * (k / 4 % 4);
        frame.span(kAtom_z)[i] = xyz[i % 6][2] + 4. + 6. * (k / 16);
    }
    return frame;
}

template <class Method>
void ipea_forces(Session& s)
{
    using namespace ATV;
    const bool polar = s.variant() == "formamide";
    auto frame = polar ? formamide_cluster(s.size(32)) : nddo_water::water_cluster(s.size(64));
    if (!polar)
        frame.box = cpu::Box::cubic(64. + 8. * (frame.nlocal() / 48));
    const auto calls = s.steps(1);
    Method method;
    if (polar)
        method.set_convergence(2e-7);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "shell population residual");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("energy", method.last_energy(), "eV");
}
} // namespace atv_perf
