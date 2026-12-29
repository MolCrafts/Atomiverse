/// Three lowest orbital curvatures on a converged polyenyl radical.
// atv_perf run --case scf.uhf-stability-cpu --size 15 --threads 1
// C15H17, 32 atoms, 169 Cartesian AOs. Python UHFStability(mf).run() versus
// PySCF 2.15.1 uhf_internal and uhf_external with Davidson, one root each, residual 1e-7 Ha.
// SCF excluded (1e-11 Ha, residual 1e-8). AMD EPYC 9655, one thread, warm then
// best of five alternating calls. Atomiverse 11.2637 s, PySCF 94.9846 s.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../core/perf.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/uhf.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.uhf-stability-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Real, imaginary and spin-mixing UHF curvatures on a converged 6-31G doublet",
                  {"polyenyl"}})
{
    const int n = s.size(15);
    if (n < 3 || n % 2 == 0)
        throw std::invalid_argument("A polyenyl doublet needs an odd number of carbons >= 3");
    cpu::Frame frame(2 * n + 2);
    frame.box = cpu::Box::cubic(4. * n);
    int index = 0;
    const auto atom = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[index] = z;
        frame.span(kAtom_mass)[index] = z == 6 ? 12.011 : 1.008;
        frame.span(kAtom_x)[index] = x;
        frame.span(kAtom_y)[index] = y;
        frame.span(kAtom_z)[index] = 0.;
        ++index;
    };
    const double u = std::sqrt(0.75);
    double x = 0.;
    double y = 0.;
    for (int i = 0; i < n; ++i)
    {
        const int sign = 1 - 2 * (i % 2);
        atom(6, x, y);
        atom(1, x, y - sign * 1.08);
        if (i == 0 || i == n - 1)
            atom(1, x + (i == 0 ? -1 : 1) * u * 1.08, y + 0.54);
        const double bond = i % 2 == 0 ? 1.40 : 1.48;
        x += u * bond;
        y += sign * bond * 0.5;
    }
    const int beta = (7 * n + 1) / 2;
    UHF mf(BasisSet::Pople631G, beta + 1, beta, 0, 1e-11, 200);
    if (s.threads() > 0)
        mf.set_threads(s.threads());
    mf.set_convergence(1e-11, 1e-8);
    mf.set_init_guess(InitGuess::MINAO);
    mf.set_diis(8, 1);
    mf.calc_energy(frame);
    UHFStabilityResult roots{};
    const auto sample = [&] { roots = Stability<UHF>(mf).run(); };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("internal", roots.internal_eigenvalue, "Ha");
    s.metric("real_to_complex", roots.real_to_complex_eigenvalue, "Ha");
    s.metric("uhf_to_ghf", roots.uhf_to_ghf_eigenvalue, "Ha");
    // A global spin rotation is a zero mode, so the minimum cannot be positive.
    s.check_invariant("spin_rotation", std::max(roots.uhf_to_ghf_eigenvalue, 0.), 1e-6, "Ha",
                      "Spin rotation symmetry of the unrestricted doublet");
}
} // namespace
