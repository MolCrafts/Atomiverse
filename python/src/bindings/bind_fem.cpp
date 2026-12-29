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

#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/elastic_modes.h"
#include "atomiverse/cpu/finite_element/molpy_exchange.h"
#include "atomiverse/cpu/finite_element/static_problem.h"

namespace fem = ATV::cpu::fem;

void bind_fem(nb::module_& m)
{
    nb::class_<fem::Element>(m, "_Element")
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
    nb::class_<fem::LinearHexahedron, fem::Element>(
        m, "LinearHexahedron",
        "Eight nodes: around the bottom face, then around the top face (the "
        "order of VTK). The shares of a face are those of a parallelogram.")
        .def(nb::init<>());

    nb::class_<fem::WeakForm>(m, "_WeakForm");
    nb::class_<fem::Elasticity, fem::WeakForm>(m, "Elasticity",
                                               "Small-strain isotropic elasticity. Unknowns: ux, uy, uz [m]; loads: "
                                               "forces [N].")
        .def(nb::init<double, double>(), nb::arg("youngs_modulus"), nb::arg("poisson_ratio"));
    nb::class_<fem::AxialBar, fem::WeakForm>(m, "AxialBar",
                                             "A straight bar along x that only stretches, for LinearSegment. "
                                             "Unknown: ux [m]; load: force [N]. axial_stiffness is Young's modulus "
                                             "times cross-section [N].")
        .def(nb::init<double>(), nb::arg("axial_stiffness"));
    nb::class_<fem::Conduction, fem::WeakForm>(m, "Conduction",
                                               "Steady heat conduction. Unknown: temperature [K]; load: heat flow "
                                               "[W].")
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

    nb::class_<fem::StaticProblem>(m, "StaticProblem", "A linear static problem K u = f on the mesh of a molpy.Frame.")
        .def(nb::init<double>(), nb::arg("tol") = 1e-6, "tol is the largest relative residual accepted from a solver.")
        .def("set_element", &fem::StaticProblem::set_element, nb::arg("element"))
        .def("set_weak_form", &fem::StaticProblem::set_weak_form, nb::arg("weak_form"))
        .def("set_linear_solver", &fem::StaticProblem::set_linear_solver, nb::arg("linear_solver"))
        .def(
            "run",
            [](const fem::StaticProblem& self, nb::object frame_obj) {
                auto frame = borrow_molpy_frame(std::move(frame_obj));
                const auto unknowns = self.unknowns();
                auto work = fem::from_molpy(*frame, unknowns);
                double residual = 0;
                {
                    nb::gil_scoped_release release;
                    residual = self.run(work);
                }
                fem::to_molpy(work, *frame, unknowns);
                return residual;
            },
            nb::arg("frame"),
            "Solve for every unknown that is not held and write it to the "
            "frame. Returns the relative residual.");
}

#endif // ATV_HAS_FEM
