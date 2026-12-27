#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/pimd.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"

using namespace ATV;

namespace {
struct PimdHandle {
    cpu::path::Pimd driver;
    cpu::Frame work;
    cpu::FrameInputSnapshot written;
    nb::object owner;

    PimdHandle(int beads, double temperature, double dt, int steps,
               std::uint64_t seed, double trap,
               const std::optional<std::string>& style)
        : driver(beads, temperature, dt, steps, seed, trap) {
        driver.units = units::from_style(python::resolve_units(style));
    }

    void run(nb::object frame, int blocks) {
        auto ref = borrow_molpy_frame(frame);
        const auto style = driver.units.name();
        auto incoming = cpu::from_molpy_for_run(*ref, style);
        if (owner.is_valid()
            && (!owner.is(frame)
                || written.changes(incoming,
                                   cpu::FrameInputSnapshot::state_input)
                       != InputChange::None))
            throw std::invalid_argument("Pimd: continue on the same unchanged "
                                        "Frame or start a new Pimd");
        work = std::move(incoming);
        driver.run(work, blocks);
        cpu::to_molpy(work, *ref);
        owner = frame;
        written.capture(cpu::from_molpy_for_run(*ref, style),
                        cpu::FrameInputSnapshot::state_input);
    }
};
} // namespace

void bind_pimd(nb::module_& m) {
    nb::class_<PimdHandle>(
        m, "Pimd",
        "Equal-mass ring polymer in run units. k_external is the trap "
        "stiffness per bead. Internal modes start in thermal equilibrium at "
        "the supplied centroid.")
        .def(nb::init<int, double, double, int, std::uint64_t, double,
                      const std::optional<std::string>&>(),
             nb::arg("n_beads") = 4, nb::arg("temperature") = 300.,
             nb::arg("dt") = 0.5, nb::arg("steps_per_block") = 10,
             nb::arg("seed") = 1, nb::arg("k_external") = 0.,
             nb::arg("units") = nb::none())
        .def(
            "set_local_pile",
            [](PimdHandle& h, double tau) { h.driver.set_local_pile(tau); },
            nb::arg("tau_centroid"),
            "Enable local PILE before the first run. Supply a finite positive "
            "centroid relaxation time in run time units. Internal modes use "
            "twice "
            "their free frequency as friction. The random stream continues "
            "across runs.")
        .def("run", &PimdHandle::run, nb::arg("frame"), nb::arg("n_blocks"),
             "Advance n_blocks and write centroid positions to the same molpy "
             "Frame. Continue with unchanged inputs.")
        .def(
            "n_beads_count",
            [](const PimdHandle& h) { return h.driver.n_beads_count(); },
            "Number of beads.")
        .def(
            "spring_constant",
            [](const PimdHandle& h) { return h.driver.spring_constant(); },
            "Link stiffness after run in energy per length squared.")
        .def(
            "mean_bead_spread",
            [](const PimdHandle& h) { return h.driver.mean_bead_spread(); },
            "Mean squared distance from the centroid in run units.")
        .def(
            "radius_of_gyration_sq",
            [](const PimdHandle& h) {
                return h.driver.radius_of_gyration_sq();
            },
            "Squared gyration radius averaged over atoms in run units.")
        .def(
            "free_particle_rg2_analytic",
            [](const PimdHandle& h) {
                return h.driver.free_particle_rg2_analytic();
            },
            "Free finite-P expectation for the run mass in squared length "
            "units.");
}
