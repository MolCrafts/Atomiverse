#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/orbital_projection.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "basis_names.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

template <class R, class U>
void bind_orbital_projection(nb::module_& m, nb::class_<R, ATV::cpu::DriverNode>& rhf,
                             nb::class_<U, ATV::cpu::DriverNode>& uhf)
{
    using namespace ATV::cpu::scf;
    using Spin = SlaterDeterminant::Spin;
    using Array = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::device::cpu>;
    using Input = std::variant<Array, std::vector<Array>>;
    auto array = [](const xt::xtensor<double, 2>& rows) {
        return to_matrix_array({rows.data(), rows.size()}, rows.shape(0), rows.shape(1));
    };
    rhf.def(
        "occupied_coefficients",
        [array](const R& self) {
            if (!self.completed || !self.method.has_result() || !self.method.converged() || self.method.periodic())
                throw std::logic_error("Occupied coefficients require converged molecular RHF");
            return array(internal::gather_occupied_columns(self.method.determinant(), Spin::alpha));
        },
        "Owned AO by occupied matrix after converged molecular RHF (per-spin occupation > 0.5).");
    uhf.def(
        "occupied_coefficients",
        [array](const U& self) {
            if (!self.completed)
                throw std::logic_error("Occupied coefficients require converged molecular UHF");
            return nb::make_tuple(array(self.method.occupied_coefficients(Spin::alpha)),
                                  array(self.method.occupied_coefficients(Spin::beta)));
        },
        "Owned alpha and beta AO by occupied matrices after converged UHF, in projection coordinates (occupation > "
        "0.5).");

    nb::class_<OrbitalProjection>(m, "OrbitalProjection",
                                  "Least-squares transfer in common laboratory axes. Each Frame supplies its units and "
                                  "image flags for unwrapping.")
        .def(
            "__init__",
            [](OrbitalProjection* self, const std::string& source, const std::string& target, double threshold) {
                new (self) OrbitalProjection(basis_from_name(source), basis_from_name(target), threshold);
            },
            nb::arg("source_basis"), nb::arg("target_basis"), nb::arg("threshold") = 1e-6)
        .def_prop_ro("source_basis", [](const OrbitalProjection& p) { return basis_set_name(p.source_basis()); })
        .def_prop_ro("target_basis", [](const OrbitalProjection& p) { return basis_set_name(p.target_basis()); })
        .def_prop_ro("threshold", &OrbitalProjection::threshold)
        .def(
            "cross_overlap",
            [array](const OrbitalProjection& p, const nb::object& source, const nb::object& target) {
                const auto a = ATV::cpu::from_molpy(*borrow_molpy_frame(source));
                const auto b = ATV::cpu::from_molpy(*borrow_molpy_frame(target));
                auto t = [&] {
                    nb::gil_scoped_release release;
                    return p.cross_overlap(a, b);
                }();
                return array(t);
            },
            nb::arg("source_frame"), nb::arg("target_frame"),
            "Dimensionless overlap with target rows and source columns, without alignment.")
        .def(
            "project",
            [array](const OrbitalProjection& p, const nb::object& source, const nb::object& target,
                    const Input& coefficients) -> nb::object {
                const auto a = ATV::cpu::from_molpy(*borrow_molpy_frame(source));
                const auto b = ATV::cpu::from_molpy(*borrow_molpy_frame(target));
                std::vector<RealMatrix> blocks;
                auto append = [&](const Array& c) {
                    auto& block = blocks.emplace_back(RealMatrix::from_shape({c.shape(0), c.shape(1)}));
                    for (size_t i = 0; i < c.shape(0); ++i)
                    {
                        for (size_t j = 0; j < c.shape(1); ++j)
                            block(i, j) = c(i, j);
                    }
                };
                const auto* single = std::get_if<Array>(&coefficients);
                if (single)
                {
                    append(*single);
                }
                else
                {
                    for (const auto& c : std::get<std::vector<Array>>(coefficients))
                        append(c);
                }
                auto results = [&] {
                    nb::gil_scoped_release release;
                    return p.project(a, b, std::span<const RealMatrix>(blocks));
                }();
                nb::list out;
                for (const auto& result : results)
                    out.append(nb::make_tuple(array(result.coefficients), result.target_rank, result.projected_rank));
                if (single)
                    return out[0];
                return out;
            },
            nb::arg("source_frame"), nb::arg("target_frame"), nb::arg("coefficients"),
            "Return (raw target coefficients, count of metric eigenvalues above threshold, projected column rank) "
            "for a real source AO by orbital matrix, or a list of these triples for separate blocks. No orbital "
            "renormalization.");
}
