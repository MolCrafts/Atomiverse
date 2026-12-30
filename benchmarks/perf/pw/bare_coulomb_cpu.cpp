#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw.h"
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case pw.bare-coulomb-ions-cpu --size 4 --threads 1 --warmup 0 --repeats 1
// QE 7.6 pw.x, PBE Gamma, is_coulomb, no beta functions, nosym, noinv,
// fixed occupations, conv_thr=1e-8 Ry, mixing_beta=.35, tprnfor and tstress.
// AMD EPYC 9655, one active thread each, 30/120 Ry. Minima of five
// alternating runs after warm-up, three calls sharing one SCF vs pw.x -in <input>.
// --size 3, 54 H, 27 bands, 96³ FFT, load 25–35, h.in, 6.40101 s vs 9.86664 s.
// --size 4, 128 H, 64 bands, 128³ FFT, load 34–119, verify.in, 21.3242 s vs 65.0454 s.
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
    // QE 7.6, same cell and grids, data-file-schema.xml total_energy/etot,
    // forces on the first pair [Ha/Bohr] and stress [Ha/Bohr³ converted to eV/Å³].
    if (n == 3)
    {
        s.check_oracle("energy", energy, -30.89142729593657, 1e-5, 0, "Ha", "QE 7.6");
        constexpr std::array<double, 6> forces{-0.003067623466475464, -0.001160226294745866, -0.0008992364652855596,
                                               0.003067842244117572,  0.00116027206576337,   0.000899273521704272};
        // Tightening conv_thr from 1e-8 to 1e-10 Ry changed stress by at most
        // 1.88e-7 eV/Å³. The bound must resolve even the smallest shear (1.67e-5).
        constexpr std::array<double, 6> tensor{-0.007439137801201287,  -0.0071283272934326005,
                                               -0.007118558835125337,  -5.3989132985680954e-05,
                                               -3.631265137931552e-05, -1.6702546107551023e-05};
        constexpr std::array keys{kAtom_fx, kAtom_fy, kAtom_fz};
        for (std::size_t i = 0; i < forces.size(); ++i)
        {
            const auto component = frame.span(keys[i % 3])[i / 3] * units::kEvPerAngstromInHartreePerBohr;
            s.check_oracle("force_" + std::to_string(i), component, forces[i], 1e-4, 0, "Ha/Bohr", "QE 7.6");
            s.check_oracle("stress_" + std::to_string(i), stress[i], tensor[i], 1e-6, 0, "eV/A^3", "QE 7.6");
        }
    }
    else if (n == 4)
    {
        s.check_oracle("energy", energy, -73.22411041985254, 1e-5, 0, "Ha", "QE 7.6");
    }
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy", energy, "Ha");
    s.metric("force_x", frame.span(kAtom_fx)[0], "eV/A");
    s.metric("stress_xy", stress[3], "eV/A^3");
}
} // namespace
