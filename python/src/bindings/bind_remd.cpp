/// @file python/src/bindings/bind_remd.cpp
#include "bind_modules.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"

#include <cmath>
#include <nanobind/stl/vector.h>
#include <utility>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/internal/remd_exchange.h"
#include "atomiverse/cpu/path/remd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/task/task_spec.h"

using namespace ATV;

namespace
{
struct RemdHandle
{
    const std::vector<double> temperatures;
    const double dt;
    const BigInt steps;
    const std::uint64_t seed;
    const double tau;
    const units::UnitSystem system;
    std::optional<cpu::task::BondHarmonicParams> spring;
    BigInt attempts = 0, accepts = 0;

    RemdHandle(std::vector<double> temperatures_, double dt_, BigInt steps_, std::uint64_t seed_, double tau_,
               const std::optional<std::string>& style)
        : temperatures(std::move(temperatures_)), dt(dt_), steps(steps_), seed(seed_), tau(tau_), system([&] {
              cpu::path::internal::validate_ladder(temperatures, dt, steps);
              cpu::path::internal::validate_thermostat_tau(tau);
              return units::from_style(python::resolve_units(style));
          }())
    {
    }

    void run(const nb::object& obj, BigInt rounds)
    {
        if (!spring)
            throw std::invalid_argument("Remd: call set_evaluator(BondHarmonic(...)) before run");
        auto frame = borrow_molpy_frame(obj);
        auto work = cpu::from_molpy_for_run(*frame, system.name());
        // BondHarmonic indexes both tables directly by raw type.
        bool found = false;
        if (work.has_bonded())
        {
            const auto& rows = work.meta.get(cpu::kTagIndex);
            const auto partners = work.span(kAtom_bond_atom);
            const auto x = work.span(kAtom_x);
            const auto y = work.span(kAtom_y);
            const auto z = work.span(kAtom_z);
            const auto count = work.span(kAtom_num_bond);
            const auto types = work.span(kAtom_bond_type);
            for (int i = 0; i < work.nlocal(); ++i)
            {
                for (int j = 0; j < count[i]; ++j)
                {
                    const auto t = static_cast<std::size_t>(types(i, j));
                    if (t >= spring->K.size() || t >= spring->r0.size() || !std::isfinite(spring->K[t]) ||
                        spring->K[t] <= 0 || !std::isfinite(spring->r0[t]) || spring->r0[t] <= 0)
                    {
                        throw std::invalid_argument("Remd: provide finite positive K and r0 for every "
                                                    "bond type_id");
                    }
                    const int other = rows.at(partners(i, j));
                    double dx = x[i] - x[other];
                    double dy = y[i] - y[other];
                    double dz = z[i] - z[other];
                    work.box.min_image(dx, dy, dz);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (!std::isfinite(r2) || r2 == 0)
                    {
                        throw std::invalid_argument("Remd: separate bonded atoms by a finite nonzero "
                                                    "minimum-image distance");
                    }
                    found = true;
                }
            }
        }
        if (!found)
            throw std::invalid_argument("Remd: supply a nonempty Frame bonds block");

        // A built native driver retains its band. Each Python call starts fresh.
        cpu::path::Remd driver(temperatures, dt, steps, seed);
        driver.set_units(system.name());
        driver.set_thermostat_tau(tau);
        auto params = *spring;
        driver.set_program_builder(
            [](cpu::md::MD& md, double, void* user) {
                const auto& p = *static_cast<const cpu::task::BondHarmonicParams*>(user);
                md.set_evaluator(cpu::BondHarmonic{p.K, p.r0});
            },
            &params);
        {
            nb::gil_scoped_release release;
            driver.run(work, rounds);
        }
        cpu::to_molpy(work, *frame);
        attempts = driver.exchange_attempts();
        accepts = driver.exchange_accepts();
    }
};
} // namespace

void bind_remd(nb::module_& m)
{
    nb::class_<RemdHandle>(m, "Remd",
                           "Temperature replica exchange with independent "
                           "velocity Verlet and CSVR programs.")
        .def(nb::init<std::vector<double>, double, int, std::uint64_t, double, const std::optional<std::string>&>(),
             nb::arg("temperatures"), nb::arg("dt"), nb::arg("steps_per_exchange") = 10, nb::arg("seed") = 1,
             nb::arg("thermostat_tau") = 100., nb::arg("units") = nb::none(),
             "Supply at least two increasing positive temperatures. dt and "
             "thermostat_tau use style time (ps in metal). Each run restarts "
             "the seed.")
        .def(
            "set_evaluator", [](RemdHandle& self, const cpu::task::BondHarmonicParams& p) { self.spring = p; },
            nb::arg("evaluator"),
            "Copy or replace BondHarmonic tables indexed by Frame bond "
            "type_id. Only harmonic bonds are supported.")
        .def("run", &RemdHandle::run, nb::arg("frame"), nb::arg("n_exchanges"),
             "Start fresh replicas from frame. Write back cold coordinates and "
             "metadata, preserving velocities, forces and box. Supply finite "
             "positive masses and nonzero minimum-image bond lengths.")
        .def_ro("exchange_attempts", &RemdHandle::attempts, "Adjacent swaps attempted in the last completed run.")
        .def_ro("exchange_accepts", &RemdHandle::accepts, "Adjacent swaps accepted in the last completed run.");
}
