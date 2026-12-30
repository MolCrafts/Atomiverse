#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw.h"
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case pw.bare-coulomb-ions-cpu --size 3 --threads 1
// QE 7.6 pw.x, PBE Gamma, is_coulomb, no beta functions, nosym, noinv,
// fixed occupations, conv_thr=1e-8 Ry, mixing_beta=.35, tprnfor and tstress.
ATV_PERF_CASE(s, {"pw.bare-coulomb-ions-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic hydrogen with bare nuclei, PBE energy, forces and stress",
                  {"pbe"},
                  0.03,
                  1e-3})
{
    const int n = s.size(3);
    if (n < 1 || n > 4)
        throw UsageError("PW replication per axis must be in [1,4]");
    cpu::Frame frame(2 * n * n * n);
    frame.box = cpu::Box::cubic(8 * n * units::kBohrInAngstrom);
    constexpr double sites[][3] = {{3.12, 3.41, 3.72}, {4.46, 3.88, 4.07}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int cell = i / 2;
        const int ix = cell / (n * n);
        const int iy = cell / n % n;
        const int iz = cell % n;
        const auto& r = sites[i % 2];
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = (r[0] + 8 * ix) * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = (r[1] + 8 * iy) * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = (r[2] + 8 * iz) * units::kBohrInAngstrom;
    }

    double energy = 0;
    double population = 0;
    std::array<double, 6> stress{};
    s.set_timed("driver", "PW", "");
    auto solve = [&] {
        cpu::pw::PW method({std::make_shared<cpu::pw::CoulombIon>(1)}, 30, cpu::xc::XCType::PBE, {}, true, 120.);
        method.set_grid({32 * n, 32 * n, 32 * n});
        method.set_extra_bands(0);
        method.set_mixing(.35);
        method.set_max_iter(250);
        method.set_convergence(1e-8);
        const auto& result = method.calc_energy(frame);
        if (!result.converged || !std::isfinite(result.energy_ha))
            throw std::runtime_error("Bare-ion SCF did not converge to a finite energy");
        energy = result.energy_ha;
        population = result.n_elec_occ;
        method.calc_forces(frame);
        stress = method.calc_stress(frame);
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.check_invariant("population", population - frame.nlocal(), 1e-8, "electrons", "One electron per proton");
    // QE 7.6, same cell and grids, data-file-schema.xml total_energy/etot [Ha].
    if (n == 3)
        s.check_oracle("energy", energy, -30.89142729593657, 1e-5, 0, "Ha", "QE 7.6");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", energy, "Ha");
    s.metric("force_x", frame.span(kAtom_fx)[0], "eV/A");
    s.metric("stress_xy", stress[3], "eV/A^3");
}
} // namespace
