// Connected spring network. Each zero-rest bond has Hessian kI,
// so only translations are null before projection of the rigid motions.
#include "../core/timer.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cpu/vibration/ir_intensities.h"
#include "atomiverse/cpu/vibration/mass_weighting.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/thermochem.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

int network_size(Session& s, int default_size)
{
    log_init({.level = spdlog::level::warn});
    const int n = s.size(default_size);
    if (n < 4)
        throw std::invalid_argument("RRHO needs at least four network sites");
    return n;
}

template <class AddBond>
void network(cpu::Frame& frame, AddBond add_bond)
{
    const int n = frame.nlocal();
    const int side = static_cast<int>(std::ceil(std::cbrt(n)));
    frame.box = cpu::Box::cubic(4 * side);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / (side * side);
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = i % side;
        frame.span(kAtom_y)[i] = (i / side) % side;
        frame.span(kAtom_z)[i] = layer;
        frame.span(kAtom_atomic_number)[i] = 6;
        frame.span(kAtom_mass)[i] = 12.011;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        for (int stride : {1, side, side * side})
        {
            if ((i / stride) % side != 0)
            {
                add_bond(i, i - stride);
            }
        }
    }
}

template <bool Weighting = false, class Driver>
void measure(Session& s, Driver& driver)
{
    const int n = network_size(s, Weighting ? 256 : 512);
    cpu::Frame frame(n);
    int bonds = 0;
    network(frame, [&](int i, int j) {
        frame.add_bond(i + 1, j + 1, 0);
        ++bonds;
    });
    frame.build_special_list();
    driver.build();
    auto timer = [&] {
        if constexpr (Weighting)
        {
            constexpr std::array numbers{26, 29, 35, 53, 79};
            for (int i = 0; i < n; ++i)
            {
                const int z = numbers[i % numbers.size()];
                frame.span(kAtom_atomic_number)[i] = z;
                frame.span(kAtom_mass)[i] = cpu::vib::mass_amu(z);
            }
            const cpu::vib::MassWeighting* weighting = nullptr;
            for (const auto& binding : driver.mounted())
            {
                if (const auto* component = dynamic_cast<const cpu::vib::MassWeighting*>(binding.component))
                {
                    if (weighting)
                        throw std::logic_error("Multiple mass weighting components");
                    weighting = component;
                }
            }
            if (!weighting)
                throw std::logic_error("Missing mass weighting component");
            return Timer(s, driver, *weighting, frame, s.steps(512));
        }
        else
        {
            return Timer(s, driver, frame, 1);
        }
    }();
    timer.warmup();
    timer.measure();
    const auto& result = driver.last_result();
    s.check_invariant("mode_count_error", double(result.frequencies.size()) - (3 * n - 6), 0, "count",
                      "Nonlinear rotor");
    s.check_invariant("imaginary_modes", result.n_imaginary, 0, "count", "Positive internal curvature");
    s.metric("bonds", bonds, "count");
    s.metric("zpe", result.zpe, "Eh");
    s.metric("u", result.u_tot, "Eh");
    s.metric("h", result.h_tot, "Eh");
    s.metric("g", result.g_tot, "Eh");
    s.metric("g_thermal", result.g_thermal, "Eh");
    s.metric("s_elec", result.s_elec, "Eh/K");
    s.metric("s_trans", result.s_trans, "Eh/K");
    s.metric("s_rot", result.s_rot, "Eh/K");
    s.metric("s_vib", result.s_vib, "Eh/K");
    s.metric("s_tot", result.s_tot, "Eh/K");
}

ATV_PERF_CASE(s,
              {"vibration.rrho-cpu", Backend::cpu, Scope::warm_e2e, "Hessian, projected modes and RRHO", {"network"}})
{
    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(vib::Phase::force).add(cpu::BondHarmonic{{2}, {0}});
    driver.set_threads(s.threads());
    measure(s, driver);
}

// atv_perf run --case vibration.mass-weighting-cpu --variant mixed-heavy --size 256 --threads 1 --warmup 1 --repeats 5 --json -
// AMD EPYC 9655, one thread, 256 sites. Best of five 256.413 us per weighting (1 min load 169.24 to 143.81).
// Each sample used the default 512 weightings and recorded 0.131 to 0.185 s of component time.
// One weighting includes the component's early returns during finite displacements.
// Reference: IUPAC 2013 weights and the closed-form harmonic stretch.
ATV_PERF_CASE(s,
              {"vibration.mass-weighting-cpu", Backend::cpu, Scope::kernel, "Hessian mass weighting", {"mixed-heavy"}})
{
    cpu::vib::Hessian driver(298.15, 1.01325, 1, 1, "", "");
    driver.on(vib::Phase::force).add(cpu::BondHarmonic{{2}, {0}});
    driver.set_threads(s.threads());
    measure<true>(s, driver);
}

cpu::vib::HessianResult network_modes(cpu::Frame& frame)
{
    const int n = frame.nlocal();
    xt::xtensor<double, 2> h = xt::zeros<double>({3 * n, 3 * n});
    network(frame, [&](int i, int j) {
        // A zero-rest bond with energy 2|ri-rj|^2 adds 4I to the graph Laplacian blocks.
        for (int axis = 0; axis < 3; ++axis)
        {
            const int a = 3 * i + axis;
            const int b = 3 * j + axis;
            h(a, a) += 4;
            h(b, b) += 4;
            h(a, b) -= 4;
            h(b, a) -= 4;
        }
    });
    cpu::vib::Hessian driver;
    return driver.run_from_cartesian(frame, std::move(h));
}

// atv_perf run --case vibration.ir-projection-cpu --size 256 --threads 1 --warmup 1 --repeats 5
// 256 carbons, 762 modes, AMD EPYC 9655, one thread. Best time per projection:
// C++ 746.269 us (512 per sample, 1 min load 194.67).
// Python ir_intensities with prepared arrays 360.239 us (128 per sample, 1 min load 107.19).
// Reference: point-charge sum rule (CODATA 2014). Diagonalization is outside timing.
ATV_PERF_CASE(s, {"vibration.ir-projection-cpu", Backend::cpu, Scope::kernel, "IR intensities", {"network"}})
{
    const int n = network_size(s, 256);
    cpu::Frame frame(n);
    const auto result = network_modes(frame);
    const auto& modes = result.normal_modes;
    const auto p = modes.shape()[1];
    s.check_invariant("mode_count_error", static_cast<double>(p) - (3 * n - 6), 0, "count", "Nonlinear rotor");

    // Disjoint xy squares have zero charge and first moment, hence no rigid response.
    const int side = static_cast<int>(std::ceil(std::cbrt(n)));
    std::vector<double> derivatives(3 * modes.shape()[0]);
    double squared_charge = 0;
    for (int i = 0; i + side + 1 < n; ++i)
    {
        const int x = i % side;
        const int y = (i / side) % side;
        if (x % 2 || y % 2 || x + 1 == side || y + 1 == side)
            continue;
        for (int offset : {0, 1, side, side + 1})
        {
            const double q = (offset == 0 || offset == side + 1) ? 0.5 : -0.5;
            squared_charge += q * q;
            for (int axis = 0; axis < 3; ++axis)
                derivatives[9 * (i + offset) + 4 * axis] = q;
        }
    }
    std::vector<double> intensities;
    auto project = [&] {
        intensities = cpu::vib::ir_intensities(frame, {modes.data(), modes.size()}, modes.shape(), derivatives,
                                               {modes.shape()[0], 3});
    };
    s.warmup(project);
    const BigInt projections = s.steps(512);
    s.measure(static_cast<double>(projections), "projection", [&] {
        for (BigInt i = 0; i < projections; ++i)
            project();
    });
    const double total = std::accumulate(intensities.begin(), intensities.end(), 0.0);
    const double expected = 3 * 974.880126308883 * squared_charge / 12.011;
    s.check_invariant("total_intensity_error", total - expected, 1e-8 * expected, "km/mol", "Point-charge sum rule");
    s.metric("modes", static_cast<double>(p), "count");
    s.metric("total_intensity", total, "km/mol");
}

// atv_perf run --case vibration.rrho-capacity-cpu --size 128 --threads 1 --warmup 1 --repeats 5
// 128 carbons, 378 modes, 50 to 1000 K in 50 K steps. Each sample batches 2048 sweeps.
// AMD EPYC 9655, one thread. Best C++ sweep 78.610 us (1 min load 34.60).
// Python best 75.965 us per sweep, 9.656 ms with one projection (1 min load 16.84).
// Reference: ideal-gas RRHO closed form (CODATA 2014), no executable to time.
ATV_PERF_CASE(s, {"vibration.rrho-capacity-cpu", Backend::cpu, Scope::kernel, "RRHO heat capacity sweep", {"network"}})
{
    const int n = network_size(s, 128);
    cpu::Frame frame(n);
    const auto result = network_modes(frame);
    const auto positive = std::count_if(result.frequencies.begin(), result.frequencies.end(),
                                        [](double frequency) { return frequency > 0; });
    s.check_invariant("positive_mode_error", positive - (3 * n - 6), 0, "count", "Connected spring network");

    std::array<std::pair<double, double>, 20> capacities;
    auto sweep = [&] {
        for (std::size_t i = 0; i < capacities.size(); ++i)
            capacities[i] = cpu::vib::Thermochem::heat_capacities(result, 50.0 * (i + 1));
    };
    s.warmup(sweep);
    const BigInt sweeps = s.steps(2048);
    s.measure(static_cast<double>(sweeps), "sweep", [&] {
        for (BigInt i = 0; i < sweeps; ++i)
            sweep();
    });
    s.metric("temperatures_per_sample", static_cast<double>(sweeps) * capacities.size(), "count");
    constexpr double kb = cpu::vib::nist::BOLTZMANN / cpu::vib::nist::HARTREE2J;
    double error = 0;
    for (const auto& [cv, cp] : capacities)
    {
        if (!std::isfinite(cv) || !std::isfinite(cp))
            throw std::runtime_error("Nonfinite RRHO heat capacity");
        error = std::max(error, std::abs(cp - cv - kb));
    }
    s.check_invariant("capacity_gap_error", error, 1e-8 * kb, "Eh/K", "Ideal gas Cp - Cv = kB");
    s.metric("cv_1000K", capacities.back().first, "Eh/K");
}

#ifdef ATV_HAS_CUDA
ATV_PERF_CASE(s,
              {"vibration.rrho-cuda", Backend::cuda, Scope::warm_e2e, "Hessian, projected modes and RRHO", {"network"}})
{
    ATV::cuda::vib::Hessian driver;
    driver.set_evaluator(ATV::cuda::BondHarmonic{{2}, {0}});
    measure(s, driver);
}
#endif
} // namespace
