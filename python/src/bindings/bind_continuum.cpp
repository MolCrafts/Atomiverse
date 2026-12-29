/// @file python/src/bindings/bind_continuum.cpp
/// @brief Atoms coupled to a finite-element solid by ties or contact.
///
/// The components are live objects that `MD.set_observer` borrows, so their
/// energies stay readable from Python. The solid crosses with the atoms in one
/// molpy.Frame (`cpu/multiscale/molpy_exchange.h`).

#if defined(ATV_HAS_FEM) && defined(ATV_HAS_MD)

#include "bind_modules.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/finite_element/molpy_exchange.h"
#include "atomiverse/cpu/multiscale/continuum_contact.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"

namespace cpu = ATV::cpu;
namespace fem = ATV::cpu::fem;

namespace
{

/// Write the ties of `mesh` to a new block of a molpy.Frame. The block is made
/// in Python because the C++ bridge writes one value per row only.
void write_ties(const cpu::Frame& mesh, nb::object& frame)
{
    const auto atom = mesh.span(cpu::kTieAtom);
    const auto nodes = mesh.span(cpu::kTieNodes);
    const auto weights = mesh.span(cpu::kTieWeights);
    const auto rows = static_cast<std::size_t>(mesh.block("ties").rows());
    const auto width = static_cast<std::size_t>(nodes.cols());
    const std::vector<std::int32_t> tag(atom.data(), atom.data() + rows);
    const std::vector<std::uint64_t> node(nodes.data(), nodes.data() + rows * width);
    const nb::object numpy = nb::module_::import_("numpy");
    const auto array = [&]<typename T>(const std::vector<T>& values) {
        return numpy.attr("array")(nb::ndarray<nb::numpy, const T, nb::ndim<1>>(values.data(), {values.size()}));
    };
    nb::object block = nb::module_::import_("molpy").attr("Block")();
    block[cpu::kTieAtom.key] = array(tag);
    block[cpu::kTieNodes.key] = array(node).attr("reshape")(rows, width);
    block[cpu::kTieWeights.key] = to_matrix_array({weights.data(), rows * width}, rows, width);
    frame["ties"] = block;
}

} // namespace

void bind_continuum(nb::module_& m)
{
    nb::class_<cpu::ContinuumContact, cpu::Component>(
        m, "ContinuumContact",
        "Frictionless point contact with a moving linear tetrahedral mesh. Interior atoms pay "
        "k/2 times squared distance to the closest exterior point. Nodal fx, fy, fz include "
        "both contact and tie reactions. Use one image and a single Verlet timestep.")
        .def(nb::init<double>(), nb::arg("stiffness"), "Finite positive stiffness k [energy/length^2].")
        .def_prop_ro("stiffness", &cpu::ContinuumContact::stiffness, "Contact stiffness k [energy/length^2].")
        .def_prop_ro("last_energy", &cpu::ContinuumContact::last_energy,
                     "Contact energy at the last force evaluation.");
    nb::class_<cpu::ContinuumTie, cpu::Component>(
        m, "ContinuumTie",
        "Springs between atoms and points of a solid: U = sum k |x_i - X_i|^2 "
        "/ 2. The block 'ties' of the frame says which atom is tied to which "
        "point (add_ties).")
        .def(nb::init<double>(), nb::arg("stiffness"), "stiffness k [energy/length^2] of each spring.")
        .def_prop_ro("last_energy", &cpu::ContinuumTie::last_energy, "U [energy] at the last force evaluation.");
    nb::class_<cpu::ElasticSolid, cpu::Component>(m, "ElasticSolid",
                                                  "An elastic solid of finite elements that moves with the atoms tied "
                                                  "to it, by the timestep of the integrator.")
        .def(nb::init<double>(), nb::arg("density"), "density [mass/volume], or the mass per length for segments.")
        .def("set_element", &cpu::ElasticSolid::set_element, nb::arg("element"))
        .def("set_weak_form", &cpu::ElasticSolid::set_weak_form, nb::arg("weak_form"))
        .def_prop_ro("last_energy", &cpu::ElasticSolid::last_energy,
                     "Elastic energy less the work of the loads [energy] at "
                     "the last force evaluation.")
        .def_prop_ro("last_kinetic_energy", &cpu::ElasticSolid::last_kinetic_energy,
                     "Kinetic energy of the solid [energy] after the last "
                     "step.");
    m.def(
        "add_ties",
        [](nb::object frame, const fem::Element& element, const std::vector<ATV::TagInt>& atoms,
           const std::vector<std::array<double, 3>>& points) {
            auto mesh = fem::from_molpy(*borrow_molpy_frame(frame), {});
            if (nb::cast<bool>(frame.attr("__contains__")("ties")))
                throw std::invalid_argument("add_ties: the frame already has ties");
            std::vector<ATV::Vec3> at;
            at.reserve(points.size());
            for (const auto& [x, y, z] : points)
                at.emplace_back(x, y, z);
            cpu::add_ties(mesh, element, atoms, at);
            write_ties(mesh, frame);
        },
        nb::arg("frame"), nb::arg("element"), nb::arg("atoms"), nb::arg("points"),
        "Tie atoms, by tag, to points of the undeformed mesh: write the block "
        "'ties' with the shape functions around each point as weights. Rows "
        "count as tags where the atoms carry no column 'tag'.");
}

#endif // ATV_HAS_FEM && ATV_HAS_MD
