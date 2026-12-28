#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/cpu/task/task_spec.h"
#include "atomiverse/cpu/units/frame.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "units_binding.h"
#include <nanobind/stl/string.h>
using namespace ATV;
namespace {
struct RpmdHandle {
    units::Style style;
    cpu::path::Rpmd driver;
    cpu::Frame work;
    cpu::FrameInputSnapshot written;
    nb::object owner, bead_template;
    RpmdHandle(int p, double temperature, double dt, double trap,
               const std::optional<std::string>& name)
        : style(units::parse_style(python::resolve_units(name))),
          driver(p, temperature, dt, trap, units::from_style(style)) {}
    bool complete = true;
    void initialize(nb::iterable beads) {
        std::vector<cpu::Frame> frames;
        std::optional<bool> images;
        bool supplied = true;
        std::vector<nb::object> inputs;
        for (auto bead : beads) {
            for (const auto& other : inputs)
                if (other.is(bead))
                    throw std::invalid_argument(
                        "Rpmd: supply distinct bead Frames");
            auto ref = borrow_molpy_frame(
                inputs.emplace_back(nb::borrow<nb::object>(bead)));
            for (auto key : {"vx", "vy", "vz", "tag"})
                supplied &= has_molpy_column(*ref, "atoms", key);
            for (auto key : {"ix", "iy", "iz"}) {
                bool present = has_molpy_column(*ref, "atoms", key);
                if (images && *images != present)
                    throw std::invalid_argument(
                        "Rpmd: supply all three images on all beads or none");
                images = present;
            }
            frames.push_back(cpu::from_molpy(*ref));
        }
        driver.initialize(std::move(frames), !images.value_or(false));
        complete = supplied;
    }
    void run(nb::object frame, BigInt steps) {
        auto ref = borrow_molpy_frame(frame);
        auto incoming = cpu::from_molpy(*ref);
        if (!owner.is_valid()
            && incoming.box.periodic() != std::array<bool, 3>{}) {
            for (auto key : {"vx", "vy", "vz", "tag"})
                if (!complete || !has_molpy_column(*ref, "atoms", key))
                    throw std::invalid_argument(
                        "Rpmd: supply tags and complete velocities");
        }
        units::require_frame_units(incoming, style);
        if (owner.is_valid()) {
            if (!owner.is(frame)
                || units::reduced_reference(work)
                       != units::reduced_reference(incoming)
                || written.changes(incoming,
                                   cpu::FrameInputSnapshot::state_input)
                       != InputChange::None)
                throw std::invalid_argument(
                    "Rpmd: continue on the same unchanged Frame");
        } else {
            // to_molpy writes results onto existing input columns.
            bead_template = frame.attr("copy")();
            work = std::move(incoming);
        }
        driver.run(work, steps);
        cpu::to_molpy(work, *ref);
        owner = frame;
        written.capture(cpu::from_molpy(*ref),
                        cpu::FrameInputSnapshot::state_input);
    }
};
} // namespace
void bind_rpmd(nb::module_& m) {
    using H = RpmdHandle;
    nb::class_<H>(m, "Rpmd",
                  "Physical-mass microcanonical dynamics of a "
                  "ring. Temperature sets spring frequencies. k_external "
                  "selects an exact isotropic trap.")
        .def(nb::init<int, double, double, double,
                      const std::optional<std::string>&>(),
             nb::arg("n_beads"), nb::arg("temperature"), nb::arg("dt"),
             nb::arg("k_external") = 0., nb::arg("units") = nb::none())
        .def("initialize", &H::initialize, nb::arg("beads"),
             "Copy distinct initial bead Frames. For periodic rings supply ix, "
             "iy, iz on every bead or omit all three for shortest links.")
        .def(
            "set_slow_evaluator",
            [](H& h, const cpu::task::BondHarmonicParams& p, int m) {
                h.driver.set_slow_evaluator(p.K, p.r0, m);
            },
            nb::arg("evaluator"), nb::arg("contracted_beads"),
            "Evaluate nonperiodic harmonic bonds on an odd subset of Fourier "
            "modes or the full ring. Set once before run.")
        .def(
            "set_evaluator",
            [](H& h, const cpu::task::BondHarmonicParams& p) {
                h.driver.set_evaluator(p.K, p.r0);
            },
            nb::arg("evaluator"), "Select BondHarmonic instead of a free ring.")
        .def(
            "set_evaluator",
            [](H& h, const cpu::task::PairLJCutParams& p) {
                if (p.typed() || !p.r4.empty() || p.tail || p.s12 != 1
                    || p.s13 != 1 || p.s14 != 1)
                    throw std::invalid_argument(
                        "Rpmd: use single-type PairLJCut without tails or "
                        "special bonds");
                h.driver.set_evaluator(p.epsilon, p.sigma, p.cutoff,
                                       p.energy_shift);
            },
            nb::arg("evaluator"),
            "Select single-type PairLJCut in a periodic orthorhombic cell.")
        .def("run", &H::run, nb::arg("frame"), nb::arg("steps"),
             "Write centroid positions, velocities and mean forces. Continue "
             "on the same unchanged Frame.")
        .def(
            "bead",
            [](H& h, int index) {
                auto& f = h.driver.bead(index);
                auto copy = h.bead_template.attr("copy")();
                cpu::to_molpy(f, *borrow_molpy_frame(copy));
                return copy;
            },
            nb::arg("index"),
            "Return a detached zero-based bead with wrapped periodic positions "
            "and image counters.")
        .def_prop_ro("steps", [](const H& h) { return h.driver.steps(); })
        .def_prop_ro("potential",
                     [](const H& h) { return h.driver.potential(); })
        .def_prop_ro("kinetic", [](const H& h) { return h.driver.kinetic(); })
        .def_prop_ro("spring", [](const H& h) { return h.driver.spring(); })
        .def_prop_ro(
            "total_energy", [](const H& h) { return h.driver.total_energy(); },
            "Extensive Hamiltonian in run units.");
}
