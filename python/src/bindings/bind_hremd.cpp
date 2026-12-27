#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/hremd.h"
#include "atomiverse/cpu/units/frame.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"
#include <algorithm>
#include <cmath>
#include <nanobind/stl/vector.h>

using namespace ATV;

namespace {
struct HRemdHandle {
    cpu::bias::DistanceCV distance;
    double center;
    cpu::path::HRemd driver;
    cpu::Frame work;
    cpu::FrameInputSnapshot written;
    nb::object owner;

    HRemdHandle(TagInt i, TagInt j, double r0, std::vector<double> ladder,
                double temperature, double dt, int steps, std::uint64_t seed,
                double tau, const std::optional<std::string>& style)
        : distance(i, j), center(r0),
          driver(std::move(ladder), temperature, dt, steps, seed) {
        if (!(center >= 0 && std::isfinite(center) && dt > 0
              && std::isfinite(dt) && tau > 0 && std::isfinite(tau)
              && std::isfinite(temperature)))
            throw std::invalid_argument(
                "HRemd: require finite nonnegative center and finite positive "
                "temperature, dt and thermostat_tau");
        for (double k : driver.lambdas)
            if (!(k > 0 && std::isfinite(k)))
                throw std::invalid_argument(
                    "HRemd: require finite positive stiffnesses");
        driver.units = units::from_style(python::resolve_units(style));
        driver.thermostat_tau = tau;
        driver.set_program_builder(
            [](cpu::md::MD& md, double k, void* data) {
                const auto& h = *static_cast<HRemdHandle*>(data);
                md.set_evaluator(cpu::bias::HarmonicBias{
                    std::make_unique<cpu::bias::DistanceCV>(h.distance), k,
                    h.center});
            },
            this);
        driver.set_energy_fn(
            [](const cpu::Frame& f, double k, void* data) {
                auto& h = *static_cast<HRemdHandle*>(data);
                // Separate Frames can have equal row revisions and different orders.
                h.distance.build(f);
                const double d = h.distance.evaluate(f, nullptr) - h.center;
                return 0.5 * k * d * d;
            },
            this);
    }

    void run(nb::object frame, int rounds) {
        auto ref = borrow_molpy_frame(frame);
        const auto style = driver.units.name();
        auto incoming = cpu::from_molpy(*ref);
        const auto source = units::has_frame_units(incoming)
                                ? units::frame_profile(incoming)
                                : style;
        if (owner.is_valid()
            && (!owner.is(frame)
                || (units::has_frame_units(work)
                    && units::frame_profile(work) != source)
                || units::reduced_reference(work)
                       != units::reduced_reference(incoming)
                || written.changes(incoming,
                                   cpu::FrameInputSnapshot::state_input)
                       != InputChange::None))
            throw std::invalid_argument("HRemd: continue on the same unchanged "
                                        "Frame or start a new HRemd");
        // Checkpoint exactly the values exported in the caller's units.
        // Mass is immutable at the molpy boundary, so keep its original bits.
        if (source != style) {
            auto converted = units::convert(incoming, style);
            driver.run(converted, rounds);
            work = units::convert(std::move(converted), source,
                                  source == "lj"
                                      ? units::reduced_reference(incoming)
                                      : std::nullopt);
            std::copy_n(incoming.span(kAtom_mass).data(), incoming.nlocal(),
                        work.span(kAtom_mass).data());
        } else {
            work = std::move(incoming);
            driver.run(work, rounds);
        }
        cpu::to_molpy(work, *ref, false);
        written.capture(work, cpu::FrameInputSnapshot::state_input);
        owner = frame;
    }
};
} // namespace

void bind_hremd(nb::module_& m) {
    nb::class_<HRemdHandle>(
        m, "HRemd",
        "Fixed-temperature exchange of harmonic distance springs between two "
        "atom tags. "
        "center is a length, lambdas are stiffnesses (energy/length²), dt and "
        "thermostat_tau are times in run units.")
        .def(nb::init<TagInt, TagInt, double, std::vector<double>, double,
                      double, int, std::uint64_t, double,
                      const std::optional<std::string>&>(),
             nb::arg("tag_i"), nb::arg("tag_j"), nb::arg("center"),
             nb::arg("lambdas"), nb::arg("temperature"), nb::arg("dt"),
             nb::arg("steps_per_exchange"), nb::arg("seed"),
             nb::arg("thermostat_tau"), nb::arg("units") = nb::none())
        .def("run", &HRemdHandle::run, nb::arg("frame"), nb::arg("n_exchanges"),
             "Write slot-zero coordinates and potential energy to frame. "
             "Supply finite positive atoms.mass for every atom. "
             "Continue on the same unchanged Frame.")
        .def(
            "exchange_attempts",
            [](const HRemdHandle& h) { return h.driver.exchange_attempts(); },
            "Cumulative attempted exchanges.")
        .def(
            "exchange_accepts",
            [](const HRemdHandle& h) { return h.driver.exchange_accepts(); },
            "Cumulative accepted exchanges.");
}
