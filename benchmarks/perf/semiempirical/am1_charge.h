/// Fresh AM1 ion forces on isolated molecules at the 32 orbital limit.
#pragma once
#include "atomiverse/cpu/semiempirical/am1.h"
#include "nddo_water.h"
#include <memory>
#include <numeric>
#include <type_traits>

namespace atv_perf::am1_charge
{
struct Site
{
    int z;
    ATV::StorageReal x, y, height; // Angstrom
};

inline constexpr Site tetramethylammonium[] = {
    {7, .014, -.019, .021},  {6, -0.86, -0.86, 0.86}, {1, -0.23, -1.49, 1.49}, {1, -1.49, -0.23, 1.49},
    {1, -1.49, -1.49, 0.23}, {6, -0.86, 0.86, -0.86}, {1, -0.23, 1.49, -1.49}, {1, -1.49, 0.23, -1.49},
    {1, -1.49, 1.49, -0.23}, {6, 0.86, -0.86, -0.86}, {1, 0.23, -1.49, -1.49}, {1, 1.49, -0.23, -1.49},
    {1, 1.49, -1.49, -0.23}, {6, 0.86, 0.86, 0.86},   {1, 0.23, 1.49, 1.49},   {1, 1.49, 0.23, 1.49},
    {1, 1.49, 1.49, 0.23},
};
inline constexpr Site cyanopropanoate[] = {
    {8, -0.61, 1.09, 0.08}, {8, -0.62, -1.06, -0.03}, {6, 0.02, -0.01, 0.02}, {6, 1.53, 0.01, -0.01},
    {1, 1.91, -0.52, 0.88}, {1, 1.88, -0.51, -0.93},  {6, 2.03, 1.44, 0.03},  {1, 1.64, 1.96, 0.91},
    {1, 1.69, 1.94, -0.87}, {6, 3.49, 1.46, 0.06},    {7, 4.65, 1.49, 0.12},
};

template <class Method>
void measure(Session& s)
{
    using namespace ATV;
    nddo_water::require_single_thread(s);
    const bool cation = s.variant() == "tetramethylammonium";
    const int charge = cation ? 1 : -1;
    const std::span<const Site> sites =
        cation ? std::span<const Site>(tetramethylammonium) : std::span<const Site>(cyanopropanoate);
    cpu::Frame frame(static_cast<LocalInt>(sites.size()));
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = sites[i].z;
        frame.span(kAtom_x)[i] = sites[i].x;
        frame.span(kAtom_y)[i] = sites[i].y;
        frame.span(kAtom_z)[i] = sites[i].height;
    }
    auto configure = [](auto& method) {
        method.set_max_iter(1000);
        // SQM 19 tight_p_conv=1, scfconv=1e-12 kcal/mol.
        method.set_convergence(1e-12, 1e-12 / 23.061);
    };
    auto fresh = [&] {
        auto method = std::make_unique<Method>(charge);
        configure(*method);
        method->calc_forces(frame);
        return method;
    };
    s.warmup([&] { fresh(); });
    // Release the previous owner between samples, just as in the
    // comparison client. Construction and the diagonal guess are timed.
    std::unique_ptr<Method> sample;
    s.measure({.units = 1,
               .unit = "call",
               .run = [&] { sample = fresh(); },
               .reset = [&] { sample.reset(); },
               .subtract = {},
               .recorded = {}});
    const auto& result = sample->last_result();
    nddo_water::check_publication(result, frame);
    const auto& charges = result.mulliken_charges;
    s.check_invariant("charge_error", std::accumulate(charges.begin(), charges.end(), 0.) - charge, 1e-10, "e",
                      "Mulliken populations count all occupied valence orbitals");
    if (cation)
    {
        // OpenMOPAC 23.2.5, AM1 CHARGE=1 1SCF GRADIENTS XYZ PRECISE
        // SCFCRT=1.D-12 DISP PULAY AUX(PRECISION=9), coordinates above.
        constexpr auto source = "OpenMOPAC 23.2.5 tetramethylammonium, nitrogen at site 0";
        s.check_oracle("total_energy", result.total_energy_ev, -877.0171033468072, 1e-6, 0., "eV", source);
        s.check_oracle("nitrogen_charge", charges[0], 0.03095957067492, 1e-7, 0., "e", source);
        constexpr double force[] = {-0.8306585047485665, 1.1756542113091784, -1.3106804390183757};
        nddo_water::check_vector(s, "nitrogen_force", true, std::span(result.forces_ev_a).first(3), force, 1e-5, "eV/A",
                                 source);
    }
    if constexpr (std::is_same_v<Method, cpu::semiempirical::AM1>)
    {
        nddo_water::check_force_invariants(s, result, frame, [&](cpu::Frame displaced) {
            Method method(charge);
            configure(method);
            return method.calc_energy(displaced).total_energy_ev;
        });
    }
    else
    {
        cpu::semiempirical::AM1 reference(charge);
        configure(reference);
        const auto& twin = reference.calc_forces(frame);
        constexpr auto why = "FP64 standalone CPU AM1 at the same SCF thresholds";
        s.check_cpu_twin("energy", result.total_energy_ev, twin.total_energy_ev, 0., 1e-9, "eV", why);
        auto compare = [&](const char* name, const auto& actual, const auto& expected, const char* unit) {
            for (std::size_t i = 0; i < actual.size(); ++i)
                s.check_cpu_twin(std::string(name) + "_" + std::to_string(i), actual[i], expected[i], 0., 1e-9, unit,
                                 why);
        };
        compare("charge", charges, twin.mulliken_charges, "e");
        compare("force", result.forces_ev_a, twin.forces_ev_a, "eV/A");
    }
    s.metric("scf_iterations", result.iterations, "count");
}
} // namespace atv_perf::am1_charge
