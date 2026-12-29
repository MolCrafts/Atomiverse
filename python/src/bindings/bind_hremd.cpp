#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/hremd.h"
#include "atomiverse/cpu/units/frame.h"
#include "bind_modules.h"
#include "molpy_frame_bridge.h"
#include "radial_setters.h"
#include "units_binding.h"
#include <algorithm>
#include <cmath>
#include <nanobind/stl/vector.h>

using namespace ATV;

namespace
{
struct HRemdHandle
{
    std::optional<cpu::bias::DistanceCV> distance;
    double center = 0;
    cpu::path::HRemd driver;
    cpu::Frame work;
    cpu::FrameInputSnapshot written;
    nb::object owner;
    nb::object replica_template;

    HRemdHandle(TagInt i, TagInt j, double r0, std::vector<double> ladder, double temperature, double dt, BigInt steps,
                std::uint64_t seed, double tau, const std::optional<std::string>& style)
        : distance(std::in_place, i, j), center(r0), driver(std::move(ladder), temperature, dt, steps, seed)
    {
        if (!(center >= 0 && std::isfinite(center)))
            throw std::invalid_argument("HRemd: require finite nonnegative center");
        for (double k : driver.lambdas())
        {
            if (!(k > 0 && std::isfinite(k)))
                throw std::invalid_argument("HRemd: require finite positive stiffnesses");
        }
        driver.set_units(python::resolve_units(style));
        driver.set_thermostat_tau(tau);
        driver.set_program_builder(
            [](cpu::md::MD& md, double k, void* data) {
                const auto& h = *static_cast<HRemdHandle*>(data);
                md.set_evaluator(
                    cpu::bias::HarmonicBias{std::make_unique<cpu::bias::DistanceCV>(*h.distance), k, h.center});
            },
            this);
        driver.set_energy_fn(
            [](const cpu::Frame& f, double k, void* data) {
                auto& h = *static_cast<HRemdHandle*>(data);
                // Separate Frames can have equal row revisions and different orders.
                h.distance->build(f);
                const double d = h.distance->evaluate(f, nullptr) - h.center;
                return 0.5 * k * d * d;
            },
            this);
    }

#ifdef ATV_HAS_EVALUATE
    HRemdHandle(std::vector<double> ladder, double temperature, double dt, BigInt steps, std::uint64_t seed, double tau,
                const std::optional<std::string>& style)
        : driver(std::move(ladder), temperature, dt, steps, seed)
    {
        for (double lambda : driver.lambdas())
            potentials::internal::checked_coupling("HRemd", lambda, 1.);
        driver.set_units(python::resolve_units(style));
        driver.set_thermostat_tau(tau);
    }
#endif

    void run(nb::object frame, BigInt rounds)
    {
        if (!owner.is_valid())
        {
            // Masses and topology are immutable at writeback. Keep them
            // independent of edits the caller makes after this run.
            replica_template = frame.attr("copy")();
        }
        auto ref = borrow_molpy_frame(frame);
        const auto* const style = driver.units().name();
        auto incoming = cpu::from_molpy(*ref);
        const auto source = units::has_frame_units(incoming) ? units::frame_profile(incoming) : style;
        if (owner.is_valid() &&
            (!owner.is(frame) || (units::has_frame_units(work) && units::frame_profile(work) != source) ||
             units::reduced_reference(work) != units::reduced_reference(incoming) ||
             written.changes(incoming, cpu::FrameInputSnapshot::state_input) != InputChange::None))
        {
            throw std::invalid_argument("HRemd: continue on the same unchanged "
                                        "Frame or start a new HRemd");
        }
        // Checkpoint exactly the values exported in the caller's units.
        // Mass is immutable at the molpy boundary, so keep its original bits.
        if (source != style)
        {
            auto converted = units::convert(incoming, style);
            driver.run(converted, rounds);
            work = units::convert(std::move(converted), source,
                                  source == "lj" ? units::reduced_reference(incoming) : std::nullopt);
            std::copy_n(incoming.span(kAtom_mass).data(), incoming.nlocal(), work.span(kAtom_mass).data());
        }
        else
        {
            work = std::move(incoming);
            driver.run(work, rounds);
        }
        cpu::to_molpy(work, *ref, false);
        written.capture(work, cpu::FrameInputSnapshot::state_input);
        owner = std::move(frame);
    }
};
} // namespace

void bind_hremd(nb::module_& m)
{
    using D = cpu::path::HRemd::Decision;
    nb::class_<D>(m, "HRemdDecision", "Fixed-temperature proposal in run energy units.")
        .def_ro("left", &D::left)
        .def_ro("right", &D::right)
        .def_ro("ui_x", &D::ui_x)
        .def_ro("uj_y", &D::uj_y)
        .def_ro("ui_y", &D::ui_y)
        .def_ro("uj_x", &D::uj_x)
        .def_ro("log_ratio", &D::log_ratio)
        .def_ro("probability", &D::probability)
        .def_ro("draw", &D::draw)
        .def_ro("accepted", &D::accepted);
    nb::class_<HRemdHandle>(m, "HRemd",
                            "Fixed-temperature exchange. With tags, lambdas are spring stiffnesses "
                            "(energy/length²) and center is a length. Without tags, supply LJSoft "
                            "and a NeighborList for couplings in [0,1]. dt and "
                            "thermostat_tau are times in run units.")
        .def(nb::init<TagInt, TagInt, double, std::vector<double>, double, double, BigInt, std::uint64_t, double,
                      const std::optional<std::string>&>(),
             nb::arg("tag_i"), nb::arg("tag_j"), nb::arg("center"), nb::arg("lambdas"), nb::arg("temperature"),
             nb::arg("dt"), nb::arg("steps_per_exchange"), nb::arg("seed"), nb::arg("thermostat_tau"),
             nb::arg("units") = nb::none())
#ifdef ATV_HAS_EVALUATE
        .def(nb::init<std::vector<double>, double, double, BigInt, std::uint64_t, double,
                      const std::optional<std::string>&>(),
             nb::arg("lambdas"), nb::arg("temperature"), nb::arg("dt"), nb::arg("steps_per_exchange"), nb::arg("seed"),
             nb::arg("thermostat_tau"), nb::arg("units") = nb::none())
        .def(
            "set_evaluator",
            [](HRemdHandle& h, const python::LJSoftParams& p) {
                if (p.coupling != 1.)
                    throw std::invalid_argument("HRemd: leave LJSoft lambda_ at 1. The ladder supplies the coupling");
                h.driver.set_evaluator(p.epsilon, p.sigma, p.cutoff, p.alpha, p.power);
            },
            nb::arg("evaluator"), "Copy LJSoft coefficients. The ladder supplies each coupling.")
        .def(
            "set_evaluator",
            [](HRemdHandle& h, const cpu::task::BondHarmonicParams& p) { h.driver.set_evaluator(p.K, p.r0); },
            nb::arg("evaluator"), "Copy common harmonic coefficients indexed by raw bond type.")
        .def(
            "set_neighbor",
            [](HRemdHandle& h, const cpu::task::NeighborListParams& p) { h.driver.set_neighbor(p.cutoff, p.skin); },
            nb::arg("neighbor"), "Register a list covering the raw LJSoft cutoff.")
        .def(
            "attempt",
            [](const HRemdHandle& h, const nb::object& x, const nb::object& y, int left, double draw) {
                if (x.is(y) || (h.owner.is_valid() && (x.is(h.owner) || y.is(h.owner))))
                    throw std::invalid_argument("HRemd: supply two distinct detached Frames");
                auto a = borrow_molpy_frame(x);
                auto b = borrow_molpy_frame(y);
                auto f = cpu::from_molpy(*a);
                auto g = cpu::from_molpy(*b);
                const auto result = h.driver.attempt(f, g, left, draw);
                cpu::to_molpy(f, *a, false);
                cpu::to_molpy(g, *b, false);
                return result;
            },
            nb::arg("x"), nb::arg("y"), nb::arg("left"), nb::arg("draw"),
            "Replay one soft-core edge in run units and publish both slot results without advancing the ladder.")
#endif
        .def(
            "replica",
            [](const HRemdHandle& h, int index) {
                auto f = h.driver.replica(index);
                auto copy = h.replica_template.attr("copy")();
                cpu::to_molpy(f, *borrow_molpy_frame(copy));
                return copy;
            },
            nb::arg("index"), "Return a detached snapshot in caller units and tag order, including velocities.")
        .def_prop_ro(
            "trace", [](const HRemdHandle& h) { return h.driver.trace(); }, "Decisions of the latest run.")
        .def_prop_ro(
            "assignment", [](const HRemdHandle& h) { return h.driver.assignment(); }, "Walker at each slot.")
        .def("run", &HRemdHandle::run, nb::arg("frame"), nb::arg("n_exchanges"),
             "Write slot-zero coordinates, images, forces and potential energy to frame. "
             "Supply finite positive atoms.mass for every atom. "
             "Continue on the same unchanged Frame.")
        .def(
            "exchange_attempts", [](const HRemdHandle& h) { return h.driver.exchange_attempts(); },
            "Cumulative attempted exchanges.")
        .def(
            "exchange_accepts", [](const HRemdHandle& h) { return h.driver.exchange_accepts(); },
            "Cumulative accepted exchanges.");
}
