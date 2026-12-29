#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/cpu/units/frame.h"
#include "bind_modules.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "path_evaluator.h"
#include "units_binding.h"
#include <memory>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <vector>
using namespace ATV;
namespace
{
/// The evaluator slots of one bead. Every bead builds its own components.
struct RpmdBead : python::PathHandle<cpu::Evaluate&>
{
    bool shared = false; ///< The value came for all beads at once.
    explicit RpmdBead(cpu::Evaluate& slots) : PathHandle(std::ref(slots)) {}
    template <class Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* name)
    {
        if (shared)
        {
            throw std::invalid_argument(std::string("Rpmd: ") + name +
                                        " keeps the state of its last geometry. Supply a list with "
                                        "one evaluator per bead");
        }
        PathHandle::set_local_evaluator(evaluator, name);
    }
};
struct RpmdHandle
{
    units::Style style;
    /// Methods the beads borrow until the driver is destroyed.
    std::vector<nb::object> mounted;
    cpu::path::Rpmd driver;
    cpu::Frame work;
    cpu::FrameInputSnapshot written;
    nb::object owner, bead_template;
    std::vector<std::unique_ptr<RpmdBead>> fast, slow;
    bool running = false;
    RpmdHandle(int p, double temperature, double dt, double trap, const std::optional<std::string>& name)
        : style(units::parse_style(python::resolve_units(name))),
          driver(p, temperature, dt, trap, units::from_style(style))
    {
    }
    bool complete = true;
    void require_idle() const
    {
        if (running)
            throw std::runtime_error("Rpmd is already running");
    }
    /// Give every bead the value, or its own item of a list.
    void mount(std::vector<std::unique_ptr<RpmdBead>>& beads, const char* setter, nb::object value)
    {
        const bool list = nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value);
        if (list)
        {
            if (nb::len(value) != beads.size())
                throw std::invalid_argument("Rpmd: supply one evaluator per bead");
            for (size_t i = 0; i < beads.size(); ++i)
            {
                for (size_t j = 0; j < i; ++j)
                {
                    if (value[i].is(value[j]))
                        throw std::invalid_argument("Rpmd: supply distinct evaluators in a list");
                }
            }
        }
        for (size_t b = 0; b < beads.size(); ++b)
        {
            beads[b]->shared = !list;
            nb::cast(beads[b].get(), nb::rv_policy::reference).attr(setter)(list ? nb::object(value[b]) : value);
        }
        mounted.push_back(std::move(value));
    }
    void set_fast(const char* setter, nb::object value)
    {
        require_idle();
        const int p = driver.beads();
        for (int b = 0; b < p; ++b)
        {
            auto& slots = driver.evaluators(b);
            if (fast.size() < static_cast<size_t>(p))
                fast.push_back(std::make_unique<RpmdBead>(slots));
        }
        mount(fast, setter, std::move(value));
    }
    void set_slow(const char* setter, nb::object value, int contracted)
    {
        require_idle();
        for (int a = 0; a < std::max(contracted, 1); ++a)
        {
            auto& slots = driver.slow_evaluators(a, contracted);
            if (slow.size() < static_cast<size_t>(contracted))
                slow.push_back(std::make_unique<RpmdBead>(slots));
        }
        mount(slow, setter, std::move(value));
    }
    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(owner.ptr());
        Py_VISIT(bead_template.ptr());
        for (const auto& value : mounted)
            Py_VISIT(value.ptr());
        for (const auto* beads : {&fast, &slow})
        {
            for (const auto& bead : *beads)
            {
                if (int stop = bead->traverse(visit, arg))
                    return stop;
            }
        }
        return 0;
    }
    void clear()
    {
        owner.reset();
        bead_template.reset();
        for (auto* beads : {&fast, &slow})
        {
            for (auto& bead : *beads)
                bead->clear();
        }
    }
    void initialize(const nb::iterable& beads)
    {
        std::vector<cpu::Frame> frames;
        std::optional<bool> images;
        bool supplied = true;
        std::vector<nb::object> inputs;
        for (auto bead : beads)
        {
            for (const auto& other : inputs)
            {
                if (other.is(bead))
                    throw std::invalid_argument("Rpmd: supply distinct bead Frames");
            }
            auto ref = borrow_molpy_frame(inputs.emplace_back(nb::borrow<nb::object>(bead)));
            for (const auto* key : {"vx", "vy", "vz", "tag"})
                supplied &= has_molpy_column(*ref, "atoms", key);
            for (const auto* key : {"ix", "iy", "iz"})
            {
                bool present = has_molpy_column(*ref, "atoms", key);
                if (images && *images != present)
                    throw std::invalid_argument("Rpmd: supply all three images on all beads or none");
                images = present;
            }
            frames.push_back(cpu::from_molpy(*ref));
        }
        driver.initialize(std::move(frames), !images.value_or(false));
        complete = supplied;
    }
    void run(nb::object frame, BigInt steps)
    {
        require_idle();
        auto ref = borrow_molpy_frame(frame);
        auto incoming = cpu::from_molpy(*ref);
        if (!owner.is_valid() && incoming.box.periodic() != std::array<bool, 3>{})
        {
            for (const auto* key : {"vx", "vy", "vz", "tag"})
            {
                if (!complete || !has_molpy_column(*ref, "atoms", key))
                    throw std::invalid_argument("Rpmd: supply tags and complete velocities");
            }
        }
        units::require_frame_units(incoming, style);
        if (owner.is_valid())
        {
            if (!owner.is(frame) || units::reduced_reference(work) != units::reduced_reference(incoming) ||
                written.changes(incoming, cpu::FrameInputSnapshot::state_input) != InputChange::None)
                throw std::invalid_argument("Rpmd: continue on the same unchanged Frame");
        }
        else
        {
            // to_molpy writes results onto existing input columns.
            bead_template = frame.attr("copy")();
            work = std::move(incoming);
        }
        for (auto* beads : {&fast, &slow})
        {
            for (auto& bead : *beads)
                bead->prototype = bead_template;
        }
        {
            RpmdBead::Running guard(running);
            nb::gil_scoped_release release;
            driver.run(work, steps);
        }
        cpu::to_molpy(work, *ref);
        owner = std::move(frame);
        written.capture(cpu::from_molpy(*ref), cpu::FrameInputSnapshot::state_input);
    }
};
} // namespace
void bind_rpmd(nb::module_& m)
{
    using H = RpmdHandle;
    nb::class_<RpmdBead> bead(m, "_RpmdBead");
    python::bind_path_evaluators(bead);
    nb::class_<H>(m, "Rpmd", nb::type_slots(python::path_gc_slots<H>()),
                  "Physical-mass dynamics of a "
                  "ring. Temperature sets spring frequencies. k_external "
                  "selects an exact isotropic trap.")
        .def(nb::init<int, double, double, double, const std::optional<std::string>&>(), nb::arg("n_beads"),
             nb::arg("temperature"), nb::arg("dt"), nb::arg("k_external") = 0., nb::arg("units") = nb::none())
        .def(
            "set_local_pile",
            [](H& h, double tau_centroid, std::uint64_t seed) {
                h.require_idle();
                h.driver.set_local_pile(tau_centroid, seed);
            },
            nb::arg("tau_centroid"), nb::arg("seed") = 1,
            "Enable local PILE before the first run with a fast or slow evaluator. "
            "The centroid relaxation time uses run time units. All beads are thermostatted.")
        .def_prop_ro("tau_centroid", [](const H& h) { return h.driver.tau_centroid(); })
        .def_prop_ro("pile_seed", [](const H& h) { return h.driver.pile_seed(); })
        .def("initialize", &H::initialize, nb::arg("beads"),
             "Copy distinct initial bead Frames. Omit the box for a nonperiodic ring or use "
             "the same fixed, fully periodic box on every bead. Supply ix, iy, iz to set q = r + H @ image "
             "even for zero images or long links. Omit all three to infer unique shortest "
             "Cartesian links from bead zero. Ties and winding require explicit images.")
        .def(
            "set_evaluator", [](H& h, nb::object value) { h.set_fast("set_evaluator", std::move(value)); },
            nb::arg("evaluator"),
            "Append an evaluator, set up once per bead. An electronic method "
            "keeps the state of its last geometry: supply a list with one "
            "method per bead. A function fills meta['energy'] and atoms fx, "
            "fy, fz of the Frame it is given.")
        .def(
            "set_neighbor", [](H& h, nb::object value) { h.set_fast("set_neighbor", std::move(value)); },
            nb::arg("comp"), "Install the neighbor list of the pair evaluators on every bead.")
        .def(
            "set_slow_evaluator",
            [](H& h, nb::object value, int contracted) { h.set_slow("set_evaluator", std::move(value), contracted); },
            nb::arg("evaluator"), nb::arg("contracted_beads"),
            "Append an evaluator on an odd subset of Fourier modes or the full "
            "ring. Use one bead count in all calls.")
        .def(
            "set_slow_neighbor",
            [](H& h, nb::object value, int contracted) { h.set_slow("set_neighbor", std::move(value), contracted); },
            nb::arg("comp"), nb::arg("contracted_beads"), "Install the neighbor list of the slow pair evaluators.")
        .def("run", &H::run, nb::arg("frame"), nb::arg("steps"),
             "Average unwrapped positions, velocities and physical forces. Write wrapped "
             "centroid positions and image counters. Continue "
             "on the same unchanged Frame.")
        .def(
            "bead",
            [](H& h, int index) {
                h.require_idle();
                const auto& f = h.driver.bead(index);
                auto copy = h.bead_template.attr("copy")();
                cpu::to_molpy(f, *borrow_molpy_frame(copy));
                return copy;
            },
            nb::arg("index"),
            "Return a detached zero-based bead with wrapped periodic positions "
            "and image counters.")
        .def_prop_ro("steps", [](const H& h) { return h.driver.steps(); })
        .def_prop_ro("potential", [](const H& h) { return h.driver.potential(); })
        .def_prop_ro("kinetic", [](const H& h) { return h.driver.kinetic(); })
        .def_prop_ro("spring", [](const H& h) { return h.driver.spring(); })
        .def_prop_ro(
            "total_energy", [](const H& h) { return h.driver.total_energy(); }, "Extensive Hamiltonian in run units.");
}
