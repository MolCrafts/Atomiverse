#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/path/rest2.h"
#include "bind_modules.h"
#include "molpy_frame_bridge.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>
#include <utility>
#include <vector>
using namespace ATV;
using cpu::path::Rest2;
namespace
{
cpu::Frame read_replica(const molrs::FrameRef& ref)
{
    using namespace cpu::internal;
    return materialize(ref, EmptyHost::reject, {}, std::nullopt, {}, FixedAtoms::reject, SpecialList::omit, false, {},
                       {}, {}, &cpu::path::kAtomSolute);
}
} // namespace
void bind_rest2(nb::module_& m)
{
    using D = Rest2::Decision;
    nb::class_<D>(m, "Rest2Decision")
        .def_ro("ui_x", &D::ui_x)
        .def_ro("uj_y", &D::uj_y)
        .def_ro("ui_y", &D::ui_y)
        .def_ro("uj_x", &D::uj_x)
        .def_ro("probability", &D::probability)
        .def_ro("components_x", &D::components_x)
        .def_ro("components_y", &D::components_y)
        .def_ro("accepted", &D::accepted);
    nb::class_<Rest2>(m, "Rest2",
                      "Periodic cutoff LJ, direct Coulomb and tempered harmonic bonds in "
                      "metal units. Supply uint64 atoms.solute.")
        .def(nb::init<double, double, double, double, double, double, double>(), nb::arg("temperature"),
             nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"), nb::arg("coulomb"), nb::arg("spring"),
             nb::arg("length"))
        .def(nb::init<double, std::vector<LJTypeCoeff>, double, double, std::map<int, std::pair<double, double>>>(),
             nb::arg("temperature"), nb::arg("coeffs"), nb::arg("cutoff"), nb::arg("coulomb"), nb::arg("bond_coeffs"),
             "Supply all LJ type pairs and a bond type to (spring, length) dictionary.")
        .def_prop_ro("coeffs", &Rest2::coeffs, nb::rv_policy::copy, "LJ rows in input order with original type IDs.")
        .def_prop_ro("bond_coeffs", &Rest2::bond_coeffs, nb::rv_policy::copy,
                     "Bond type IDs mapped to (spring [eV/Å²], length [Å]).")
        .def(
            "evaluate",
            [](const Rest2& h, const nb::object& frame, double l) {
                auto ref = borrow_molpy_frame(frame);
                auto f = read_replica(*ref);
                double u = h.evaluate(f, l);
                cpu::to_molpy(f, *ref, false);
                return u;
            },
            nb::arg("frame"), nb::arg("lambda_"), "Write forces and virial and return the energy in eV.")
        .def("_attempt_round",
             [](const Rest2& h, const nb::tuple& slots, const nb::tuple& lambdas, const nb::tuple& draws) {
                 if (slots.size() != lambdas.size() || slots.size() != 2 * draws.size())
                     throw std::invalid_argument("REST2 requires two slots per draw");
                 // Keep the native replicas private until every proposal succeeds.
                 std::vector<std::pair<rust::Box<molrs::FrameRef>, cpu::Frame>> staged;
                 staged.reserve(slots.size());
                 for (auto slot : slots)
                 {
                     auto ref = borrow_molpy_frame(nb::borrow<nb::object>(slot));
                     auto frame = read_replica(*ref);
                     staged.emplace_back(std::move(ref), std::move(frame));
                 }
                 nb::list decisions;
                 for (size_t i = 0; i < slots.size(); i += 2)
                 {
                     decisions.append(h.attempt(staged[i].second, staged[i + 1].second, nb::cast<double>(lambdas[i]),
                                                nb::cast<double>(lambdas[i + 1]), nb::cast<double>(draws[i / 2])));
                 }
                 for (auto& [ref, frame] : staged)
                     cpu::to_molpy(frame, *ref, false);
                 return decisions;
             })
        .def(
            "attempt",
            [](const Rest2& h, const nb::object& x, const nb::object& y, double li, double lj, double u) {
                if (x.is(y))
                    throw std::invalid_argument("Rest2 requires distinct frames");
                auto a = borrow_molpy_frame(x);
                auto b = borrow_molpy_frame(y);
                auto f = read_replica(*a);
                auto g = read_replica(*b);
                auto result = h.attempt(f, g, li, lj, u);
                cpu::to_molpy(f, *a, false);
                cpu::to_molpy(g, *b, false);
                return result;
            },
            nb::arg("x"), nb::arg("y"), nb::arg("li"), nb::arg("lj"), nb::arg("draw"),
            "Replay one exchange and publish both final configurations and "
            "results.");
}
