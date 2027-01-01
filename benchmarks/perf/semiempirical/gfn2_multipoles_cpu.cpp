#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include <array>
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// H-(Gly)128-OH, 899 atoms, 2438 orbitals, 0 K, origin halfway along the backbone.
// AMD EPYC 9754, one active thread each, best of five alternating pairs after warm-up.
// Python calc_energy + last_dipole + last_quadrupole took 42.4550 s, xtb 6.8.0 took 71.6132 s.
// xtb gly.xyz --gfn 2 --chrg 0 --uhf 0 --etemp 0 --acc 0.0001 --iterations 500 --norestart --json --parallel 1
// Both full molecular moments were read before rounding. Maximum component error 1.32e-5 a.u.
ATV_PERF_CASE(s, {"semiempirical.gfn2-multipoles-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 energy and molecular multipoles on a polar peptide chain, size in residues",
                  {"peptide"},
                  0.03,
                  1e-5})
{
    const int residues = s.size(128);
    auto frame = polyglycine::geometry(residues, false);
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kAtom_x)[i] -= 3.61 * residues / 2;
    cpu::semiempirical::GFN2 method;
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    std::array<double, 3> dipole{};
    std::array<double, 6> quad{};
    const auto run = [&] {
        method.calc_energy(frame);
        dipole = method.last_dipole();
        quad = method.last_quadrupole();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("dipole_x", dipole[0], "e Bohr");
    s.metric("quadrupole_xy", quad[1], "e Bohr^2");
    s.check_invariant("residual", method.last_scc_residual(), method.tol(), "a.u.", "Maximum SCC residual");
    s.check_invariant("trace", std::abs(quad[0] + quad[2] + quad[5]), 1e-6, "e Bohr^2",
                      "The Buckingham quadrupole is traceless up to cancellation of squared distances");
    s.check_invariant("dipole_z", std::abs(dipole[2]), 1e-7, "e Bohr", "Reflection symmetry across the peptide plane");
}
} // namespace
