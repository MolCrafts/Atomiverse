/// @file python/src/bindings/bind_continuum.cpp
/// @brief Atoms coupled to a finite-element solid by ties or contact.
///
/// The components are live objects that `MD.set_observer` borrows, so their
/// energies stay readable from Python. The solid crosses with the atoms in one
/// molpy.Frame (`cpu/multiscale/molpy_exchange.h`).

#if defined(ATV_HAS_FEM) && defined(ATV_HAS_MD)

#include "bind_modules.h"
#include "method_entry.h"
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
#include "atomiverse/cpu/multiscale/molpy_exchange.h"
#include "atomiverse/cpu/multiscale/static_continuum_tie.h"

namespace cpu = ATV::cpu;
namespace fem = ATV::cpu::fem;

namespace
{

std::vector<ATV::Vec3> tie_points(const std::vector<std::array<double, 3>>& points)
{
    std::vector<ATV::Vec3> result;
    result.reserve(points.size());
    for (const auto& [x, y, z] : points)
        result.emplace_back(x, y, z);
    return result;
}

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

// Keep the prescribed geometry, box, velocities and identifiers exactly as
// supplied. The ordinary trajectory write-back would replace those as well.
template <bool Forces>
auto equilibrium(const cpu::StaticContinuumTie& self, const nb::object& frame)
{
    require_no_launcher();
    auto src = borrow_molpy_frame(frame);
    auto work = cpu::from_molpy(*src, cpu::kSolidBlocks);
    auto solid = cpu::solid_from_molpy(*src);
    for (auto& [name, block] : solid.blocks)
    {
        if (name != "atoms")
            work.blocks.insert_or_assign(name, std::move(block));
    }
    {
        nb::gil_scoped_release release;
        if constexpr (Forces)
        {
            self.calc_forces(work);
        }
        else
        {
            self.calc_energy(work);
        }
    }
    fem::to_molpy(work, *src, self.problem().unknowns());
    const auto count = static_cast<std::size_t>(work.block("nodes").rows());
    for (int d = 0; d < 3; ++d)
    {
        for (const auto& key : {cpu::kNodeTieForce[d], cpu::kNodeReaction[d]})
            molrs::frame_set_column_f64(*src, "nodes", key.key, {work.span(key).data(), count});
    }
    const auto atoms = static_cast<std::size_t>(work.nlocal());
    constexpr std::array keys{ATV::kAtom_fx, ATV::kAtom_fy, ATV::kAtom_fz};
    for (const auto& key : keys)
        molrs::frame_set_column_f64(*src, "atoms", key.key, {work.span(key).data(), atoms});
    for (const auto& key : {ATV::kEnergy, cpu::kStoredEnergy})
        frame.attr("meta")[key.key] = nb::float_(work.meta.get(key));
    if constexpr (Forces)
    {
        std::vector<double> flat(3 * atoms);
        for (std::size_t d = 0; d < keys.size(); ++d)
        {
            const auto column = work.span(keys[d]);
            for (std::size_t i = 0; i < atoms; ++i)
                flat[3 * i + d] = column[i];
        }
        return to_force_array(flat);
    }
    else
    {
        return work.meta.get(ATV::kEnergy);
    }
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
    nb::class_<cpu::StaticContinuumTie>(
        m, "StaticContinuumTie",
        "Equilibrate an AxialBar or Elasticity mesh attached to prescribed atoms by add_ties. "
        "Both calls update displacements, atom and node forces, support reactions, energy "
        "and stored_energy in Frame units.")
        .def(nb::init<fem::StaticProblem, double>(), nb::arg("problem"), nb::arg("stiffness"),
             "Copy a StaticProblem without rigid-plane contact and use stiffness [energy/length²] per tie.")
        .def_prop_ro("stiffness", &cpu::StaticContinuumTie::stiffness)
        .def_prop_ro("problem", &cpu::StaticContinuumTie::problem, nb::rv_policy::copy)
        .def("calc_energy", &equilibrium<false>, nb::arg("frame"),
             "Return the equilibrium potential including load work [energy].")
        .def("calc_forces", &equilibrium<true>, nb::arg("frame"),
             "Return the negative potential gradient on atoms, shape (N, 3) [force].");
    nb::class_<cpu::ContinuumTie, cpu::Component>(
        m, "ContinuumTie",
        "Springs between atoms and points of a solid: U = sum k |x_i - X_i|^2 "
        "/ 2. The block 'ties' of the frame says which atom is tied to which "
        "point (add_ties).")
        .def(nb::init<double>(), nb::arg("stiffness"), "stiffness k [energy/length^2] of each spring.")
        .def_prop_ro("last_energy", &cpu::ContinuumTie::last_energy, "U [energy] at the last force evaluation.");
    nb::enum_<cpu::SolidCoupling>(m, "SolidCoupling")
        .value("ExternalForces", cpu::SolidCoupling::ExternalForces)
        .value("MassProjection", cpu::SolidCoupling::MassProjection);
    nb::class_<cpu::ElasticSolid, cpu::Component>(m, "ElasticSolid",
                                                  "An elastic solid of finite elements that moves with the atoms tied "
                                                  "to it, by the timestep of the integrator.")
        .def(nb::init<double, cpu::SolidCoupling>(), nb::arg("density"),
             nb::arg("coupling") = cpu::SolidCoupling::ExternalForces,
             "Density [mass/volume], or mass per length for segments. MassProjection uses ties directly.")
        .def_prop_ro("coupling", &cpu::ElasticSolid::coupling, "How the solid exchanges momentum with atoms.")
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
            cpu::add_ties(mesh, element, atoms, tie_points(points));
            write_ties(mesh, frame);
        },
        nb::arg("frame"), nb::arg("element"), nb::arg("atoms"), nb::arg("points"),
        "Tie atoms, by tag, to points of the undeformed mesh: write the block "
        "'ties' with the shape functions around each point as weights. Rows "
        "count as tags where the atoms carry no column 'tag'.");
    m.def(
        "add_surface_ties",
        [](nb::object frame, const std::vector<std::vector<int>>& faces, const std::vector<std::int32_t>& atoms,
           const std::vector<std::array<double, 3>>& points) {
            const auto src = borrow_molpy_frame(frame);
            if (molrs::frame_has_block(*src, "ties"))
                throw std::invalid_argument("add_surface_ties: the frame already has ties");
            auto mesh = molrs::frame_has_block(*src, "atoms") ? cpu::from_molpy(*src, cpu::kSolidBlocks) : cpu::Frame{};
            fem::internal::read_node_positions(*src, mesh);
            const std::vector<ATV::TagInt> tags(atoms.begin(), atoms.end());
            cpu::add_surface_ties(mesh, faces, tags, tie_points(points));
            write_ties(mesh, frame);
        },
        nb::arg("frame"), nb::arg("faces"), nb::arg("atoms"), nb::arg("points"),
        "Tie atom tags to reference points on triangles and bilinear quadrilaterals. "
        "Supply node rows around each face in cyclic order. A shared edge must "
        "give the same nodal weights from either face.");
}

#endif // ATV_HAS_FEM && ATV_HAS_MD
