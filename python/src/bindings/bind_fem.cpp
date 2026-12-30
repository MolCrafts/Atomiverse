/// @file python/src/bindings/bind_fem.cpp
/// @brief Static finite elements and elastic modes.
///
/// The mesh crosses as a molpy.Frame (`cpu/finite_element/molpy_exchange.h`),
/// so no mesh type is bound. The abstract parts are registered under private
/// names: they are what the setters accept, not something to construct.

#ifdef ATV_HAS_FEM

#include "bind_modules.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/finite_element/elastic_modes.h"
#include "atomiverse/cpu/finite_element/euler_bernoulli_beam.h"
#include "atomiverse/cpu/finite_element/internal/j2_return.h"
#include "atomiverse/cpu/finite_element/j2_plasticity.h"
#include "atomiverse/cpu/finite_element/molpy_exchange.h"
#include "atomiverse/cpu/finite_element/static_problem.h"
#include "atomiverse/cpu/finite_element/thin_shell.h"

namespace fem = ATV::cpu::fem;

void bind_fem(nb::module_& m)
{
    nb::class_<fem::Element>(m, "_Element")
        .def_prop_ro(
            "points_per_element", [](const fem::Element& self) { return self.points().size(); },
            "Quadrature points per element, in integration order.")
        .def("order", &fem::Element::order, "Degree up to which every polynomial is reproduced.")
        .def(
            "nodes",
            [](const fem::Element& self) {
                std::vector<double> at;
                for (const ATV::Vec3& node : self.nodes())
                    at.insert(at.end(), {node.x(), node.y(), node.z()});
                return to_matrix_array(at, at.size() / 3, 3);
            },
            "Reference positions of the nodes, shape (nodes, 3); the corners "
            "come first.")
        .def(
            "faces",
            [](const fem::Element& self) {
                std::vector<std::vector<std::pair<int, double>>> faces;
                for (const fem::Face& face : self.faces())
                {
                    auto& nodes = faces.emplace_back();
                    for (const auto& [node, share] : face)
                        nodes.emplace_back(node, share);
                }
                return faces;
            },
            "The nodes on each boundary face, as (node, share of a uniform "
            "flux) pairs.");
    nb::class_<fem::LinearSegment, fem::Element>(m, "LinearSegment", "Two nodes on a line; the gradient is constant.")
        .def(nb::init<>());
    nb::class_<fem::LinearTriangle, fem::Element>(
        m, "LinearTriangle", "Three corners with constant surface gradients and equal shares of each edge.")
        .def(nb::init<>());
    nb::class_<fem::LinearTetrahedron, fem::Element>(m, "LinearTetrahedron", "Four nodes; the gradient is constant.")
        .def(nb::init<>());
    nb::class_<fem::QuadraticTetrahedron, fem::Element>(
        m, "QuadraticTetrahedron",
        "Ten nodes: the corners, then the middles of the edges 01, 12, 02, "
        "03, 13 and 23 (the order of VTK).")
        .def(nb::init<>());
    nb::class_<fem::QuadraticHexahedron, fem::Element>(
        m, "QuadraticHexahedron",
        "Twenty nodes: those of a LinearHexahedron, then the edge middles "
        "around the bottom, around the top and up the sides.")
        .def(nb::init<>());
    nb::enum_<fem::HexahedronStrain>(m, "HexahedronStrain", "Strain interpolation for LinearHexahedron.")
        .value("Standard", fem::HexahedronStrain::Standard)
        .value("Enhanced", fem::HexahedronStrain::Enhanced);
    nb::class_<fem::LinearHexahedron, fem::Element>(
        m, "LinearHexahedron",
        "Eight nodes: around the bottom face, then around the top face (the "
        "order of VTK). The shares of a face are those of a parallelogram. "
        "Standard is the default. Enhanced reduces bending stiffness from shear locking "
        "and requires Elasticity (displacements in m, forces in N).")
        .def(nb::init<fem::HexahedronStrain>(), nb::arg("strain") = fem::HexahedronStrain::Standard)
        .def_prop_ro("strain", &fem::LinearHexahedron::strain, "Strain interpolation chosen at construction.");

    m.def(
        "add_brick_mesh",
        [](const nb::object& frame, const fem::Element& element, std::array<int, 3> counts, std::array<double, 3> lower,
           std::array<double, 3> upper) {
            const auto ref = borrow_molpy_frame(frame);
            if (molrs::frame_has_block(*ref, "nodes") || molrs::frame_has_block(*ref, "elements"))
                throw std::invalid_argument("add_brick_mesh requires a frame without nodes or elements");
            ATV::cpu::Frame mesh;
            fem::add_brick_mesh(mesh, element, counts, lower, upper);
            const nb::object block = nb::module_::import_("molpy").attr("Block");
            nb::object nodes = block();
            const auto size = static_cast<std::size_t>(mesh.block("nodes").rows());
            for (const auto& key : fem::kNodePosition)
                nodes[key.key] = to_vector_array({mesh.span(key).data(), size});

            nb::object elements = block();
            const auto ids = mesh.span(fem::kElementNodes);
            const auto rows = static_cast<std::size_t>(mesh.block("elements").rows());
            const auto width = static_cast<std::size_t>(ids.cols());
            using Connectivity = nb::ndarray<nb::numpy, std::uint64_t, nb::ndim<2>>;
            elements[fem::kElementNodes.key] =
                to_owned_array<Connectivity>(std::span<const int>(ids.data(), rows * width), {rows, width});
            frame["nodes"] = nodes;
            frame["elements"] = elements;
        },
        nb::arg("frame"), nb::arg("element"), nb::arg("counts"), nb::arg("lower"), nb::arg("upper"),
        "Add a uniform axis-aligned LinearHexahedron or QuadraticHexahedron mesh in place and return None. "
        "Give positive cell counts and finite increasing bounds [m] in xyz order. Both nodes and elements "
        "must be absent. Supply loads, unknowns and constraints separately.");

    nb::class_<fem::WeakForm>(m, "_WeakForm");
    nb::enum_<fem::VolumetricStrain>(m, "VolumetricStrain")
        .value("Element", fem::VolumetricStrain::Element)
        .value("Nodal", fem::VolumetricStrain::Nodal);
    nb::class_<fem::Elasticity, fem::WeakForm>(m, "Elasticity",
                                               "Small-strain isotropic elasticity. Unknowns: ux, uy, uz [m]; loads: "
                                               "forces [N]. Element uses full integration. Nodal averages volume "
                                               "change at vertices of LinearTetrahedron only.")
        .def(nb::init<double, double, fem::VolumetricStrain>(), nb::arg("youngs_modulus"), nb::arg("poisson_ratio"),
             nb::arg("volumetric_strain") = fem::VolumetricStrain::Element)
        .def_prop_ro("volumetric_strain", &fem::Elasticity::volumetric_strain)
        .def_prop_ro("bulk_modulus", &fem::Elasticity::bulk_modulus, "Bulk modulus [Pa].");
    nb::class_<fem::ThinShell, fem::WeakForm>(
        m, "ThinShell",
        "Isotropic membrane and Kirchhoff bending on LinearTriangle parallel to xy. "
        "Young's modulus [Pa] and thickness [m] must be positive, -1 < poisson_ratio < 0.5. "
        "Apply forces [N] to ux, uy, uz and moments [N m] to slope_x, slope_y, the positive derivatives of uz. "
        "StaticProblem requires at least one held node for each slope even when uz supports prevent rigid tilts. "
        "Fully free slopes are unsupported.")
        .def(nb::init<double, double, double>(), nb::arg("youngs_modulus"), nb::arg("poisson_ratio"),
             nb::arg("thickness"))
        .def_prop_ro("youngs_modulus", &fem::ThinShell::youngs_modulus, "Young's modulus [Pa].")
        .def_prop_ro("poisson_ratio", &fem::ThinShell::poisson_ratio, "Poisson's ratio [dimensionless].")
        .def_prop_ro("thickness", &fem::ThinShell::thickness, "Full shell thickness [m].");
    nb::class_<fem::AxialBar, fem::WeakForm>(m, "AxialBar",
                                             "A straight bar along x that only stretches, for LinearSegment. "
                                             "Unknown: ux [m]; load: force [N]. axial_stiffness is Young's modulus "
                                             "times cross-section [N].")
        .def(nb::init<double>(), nb::arg("axial_stiffness"));
    nb::class_<fem::EulerBernoulliBeam, fem::WeakForm>(
        m, "EulerBernoulliBeam",
        "Small-rotation bending and extension on LinearSegment parallel to xy. "
        "Supply positive finite EA [N] and EI [N m²]. Apply forces [N] to ux, uy [m] "
        "and moments [N m] to rotation_z [rad], positive counterclockwise about +z. "
        "Connected segments share rotation_z. Hold each field at least once.")
        .def(nb::init<double, double>(), nb::arg("axial_stiffness"), nb::arg("flexural_rigidity"))
        .def_prop_ro("axial_stiffness", &fem::EulerBernoulliBeam::axial_stiffness, "Axial stiffness EA [N].")
        .def_prop_ro("flexural_rigidity", &fem::EulerBernoulliBeam::flexural_rigidity, "Flexural rigidity EI [N m²].");
    nb::class_<fem::Conduction, fem::WeakForm>(
        m, "Conduction",
        "Steady conduction with conductivity [W/(m K)] and temperature [K]. "
        "Optional heat_flux rows (element_row, face, flux) add uniform inward flux [W/m²] "
        "on affine exterior solid faces to temperature_load [W]. Both indices start at zero.")
        .def(nb::init<double>(), nb::arg("conductivity"));

    nb::class_<fem::LinearSolver>(m, "_LinearSolver");
    nb::class_<fem::ConjugateGradient, fem::LinearSolver>(m, "ConjugateGradient",
                                                          "Jacobi-preconditioned conjugate gradient.")
        .def(nb::init<double, int>(), nb::arg("tol"), nb::arg("max_iter"));
    nb::class_<fem::BandCholesky, fem::LinearSolver>(
        m, "BandCholesky",
        "Direct band Cholesky factorization. Memory grows with the bandwidth, "
        "so number the nodes along the longest side.")
        .def(nb::init<>());

    nb::class_<fem::SparseCholesky, fem::LinearSolver>(
        m, "SparseCholesky",
        "Sparse direct LDLᵀ with automatic reordering. Requires a positive-definite reduced stiffness. "
        "Rejects numerically singular pivots even for zero load.")
        .def(nb::init<>());

    nb::class_<fem::ElasticModes>(
        m, "ElasticModes",
        "Free vibrations with lumped masses. Use density in kg/m for AxialBar or kg/m³ for Elasticity.")
        .def(nb::init<double>(), nb::arg("density"))
        .def_prop_ro("density", &fem::ElasticModes::density)
        .def("set_element", &fem::ElasticModes::set_element, nb::arg("element"))
        .def("set_weak_form", &fem::ElasticModes::set_weak_form, nb::arg("weak_form"))
        .def(
            "run",
            [](fem::ElasticModes self, nb::object frame_obj) {
                auto frame = borrow_molpy_frame(std::move(frame_obj));
                const auto mesh = fem::from_molpy(*frame, self.unknowns());
                auto [omega, modes] = [&] {
                    nb::gil_scoped_release release;
                    return self.run(mesh);
                }();
                return nb::make_tuple(to_vector_array(omega),
                                      to_matrix_array(modes, omega.size(), modes.size() / omega.size()));
            },
            nb::arg("frame"),
            "Return (omega, modes) without changing the frame. For f free components and D total, "
            "omega has shape (f,) in rad/s and modes has shape (f, D) in kg^(-1/2) with SI inputs. "
            "Rows follow ascending frequency, including zeros. Columns follow node then component.");

    nb::class_<fem::J2Plasticity>(
        m, "J2Plasticity",
        "Small-strain associative von Mises flow on standard solids. E, initial yield stress and linear "
        "isotropic hardening slope H are positive stresses [Pa]. Use -1 < poisson_ratio < 0.5.")
        .def(nb::init<double, double, double, double, double, int>(), nb::arg("youngs_modulus"),
             nb::arg("poisson_ratio"), nb::arg("yield_stress"), nb::arg("hardening_modulus"), nb::arg("tol") = 1e-12,
             nb::arg("max_iter") = 30)
        .def_prop_ro("youngs_modulus", &fem::J2Plasticity::youngs_modulus)
        .def_prop_ro("poisson_ratio", &fem::J2Plasticity::poisson_ratio)
        .def_prop_ro("yield_stress", &fem::J2Plasticity::yield_stress)
        .def_prop_ro("hardening_modulus", &fem::J2Plasticity::hardening_modulus)
        .def_prop_ro("tol", &fem::J2Plasticity::tol)
        .def_prop_ro("max_iter", &fem::J2Plasticity::max_iter)
        .def("set_element", &fem::J2Plasticity::set_element, nb::arg("element"))
        .def("set_linear_solver", &fem::J2Plasticity::set_linear_solver, nb::arg("linear_solver"))
        .def(
            "run",
            [](const fem::J2Plasticity& self, const nb::object& frame_obj) {
                // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): setters may run without our GIL.
                const auto problem = self;
                auto frame = borrow_molpy_frame(frame_obj);
                auto work = fem::from_molpy(*frame, fem::Elasticity::kUnknowns);
                fem::internal::read_j2_history(*frame, work);
                double residual = 0;
                {
                    nb::gil_scoped_release release;
                    residual = problem.run(work);
                }
                nb::object points = frame_obj["j2"].attr("copy")();
                const auto count = static_cast<std::size_t>(work.block("j2").rows());
                const auto publish = [&](const auto& key) {
                    points[key.key] = to_vector_array({work.span(key).data(), count});
                };
                for (const auto& key : fem::internal::kPlastic)
                    publish(key);
                publish(fem::internal::kAlpha);
                for (const auto& key : fem::internal::kStress)
                    publish(key);
                fem::to_molpy(work, *frame, fem::Elasticity::kUnknowns);
                frame_obj["j2"] = points;
                return residual;
            },
            nb::arg("frame"),
            "Solve one target increment and return the scaled free force residual. Supply total loads [N], "
            "held displacements [m] and committed j2 history. On equilibrium update displacement, history "
            "and point stresses [Pa]. Failed solves leave the frame unchanged.");

    nb::class_<fem::RigidPlane>(m, "RigidPlane", "Frictionless half-space n·x >= offset [m]. The normal is normalized.")
        .def(
            "__init__",
            [](fem::RigidPlane* self, const std::array<double, 3>& normal, double offset) {
                new (self) fem::RigidPlane({normal[0], normal[1], normal[2]}, offset);
            },
            nb::arg("normal"), nb::arg("offset"))
        .def_prop_ro(
            "normal",
            [](const fem::RigidPlane& plane) {
                const auto& n = plane.normal();
                return std::array{n.x(), n.y(), n.z()};
            },
            "Unit direction of the force on the body.")
        .def_prop_ro("offset", &fem::RigidPlane::offset, "Signed distance from the origin [m].");

    nb::class_<fem::StaticProblem>(m, "StaticProblem",
                                   "Static equilibrium on a molpy.Frame mesh, optionally with rigid contact.")
        .def(nb::init<double>(), nb::arg("tol") = 1e-6, "tol is the largest relative residual accepted from a solver.")
        .def("set_element", &fem::StaticProblem::set_element, nb::arg("element"))
        .def("set_weak_form", &fem::StaticProblem::set_weak_form, nb::arg("weak_form"))
        .def("set_linear_solver", &fem::StaticProblem::set_linear_solver, nb::arg("linear_solver"))
        .def("set_contact", &fem::StaticProblem::set_contact, nb::arg("plane").none(),
             "Constrain nodes.contact_candidate (int32, 0 or 1) against a RigidPlane. None disables contact.")
        .def_prop_ro("contact", &fem::StaticProblem::contact, nb::rv_policy::copy, "The current RigidPlane or None.")
        .def(
            "run",
            // NOLINTNEXTLINE(performance-unnecessary-value-param): snapshot plane and components before releasing the GIL
            [](fem::StaticProblem self, nb::object frame_obj) {
                auto frame = borrow_molpy_frame(std::move(frame_obj));
                const auto unknowns = self.unknowns();
                const bool contact = self.contact().has_value();
                auto work = fem::from_molpy(*frame, unknowns, contact);
                double residual = 0;
                {
                    nb::gil_scoped_release release;
                    residual = self.run(work);
                }
                fem::to_molpy(work, *frame, unknowns, contact);
                return residual;
            },
            nb::arg("frame"),
            "Solve for every unknown that is not held and write it to the "
            "frame. Returns the relative residual. With contact, write contact_gap [m], contact_f{x,y,z} and "
            "support_f{x,y,z} [N] and return the maximum scaled contact and equilibrium error.");
}

#endif // ATV_HAS_FEM
