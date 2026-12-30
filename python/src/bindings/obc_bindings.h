#pragma once
#include "atomiverse/core/frame_schema.h"
#include "result_array.h"
#include <nanobind/stl/vector.h>

#include <numbers>

namespace ATV::python
{
inline constexpr double obc1_gamma = 28.3919551 / (4 * std::numbers::pi);
inline constexpr double obc2_gamma = 2.25936;

template <class Term>
void bind_born_results(nb::class_<Term>& cls)
{
    cls.def_prop_ro(
           "born_radii", [](const Term& term) { return to_vector_array(term.born_radii()); }, nb::rv_policy::move,
           "Copy of Born radii in run lengths, aligned with radius_tags.")
        .def_prop_ro(
            "radius_tags",
            [](const Term& term) {
                using Tags = nb::ndarray<nb::numpy, TagInt, nb::ndim<1>>;
                auto tags = term.radius_tags();
                return to_owned_array<Tags>(tags, {tags.size()});
            },
            nb::rv_policy::move, "Copy of atom tags paired with born_radii.")
        .def_prop_ro("polar_energy", &Term::polar_energy, "Polar energy in run units.")
        .def_prop_ro("ace_energy", &Term::ace_energy, "Surface energy in run units.");
}

template <class Cutoff = double, class Term>
void bind_obc(nb::class_<Term>& cls, double gamma)
{
    using Mode = Term::Mode;
    if constexpr (requires { &Term::kappa; })
    {
        cls.def(nb::init<std::vector<double>, std::vector<double>, Mode, Cutoff, double, double, double, double>(),
                nb::arg("radii"), nb::arg("scales"), nb::arg("mode") = Mode::NoCutoff, nb::arg("cutoff") = Cutoff{},
                nb::arg("solute") = 1., nb::arg("solvent") = 78.3, nb::arg("gamma") = gamma, nb::arg("kappa") = 0.)
            .def_prop_ro("kappa", &Term::kappa, "Inverse screening length in inverse run lengths.");
    }
    else
    {
        cls.def(nb::init<std::vector<double>, std::vector<double>, Mode, Cutoff, double, double, double>(),
                nb::arg("radii"), nb::arg("scales"), nb::arg("mode") = Mode::NoCutoff, nb::arg("cutoff") = Cutoff{},
                nb::arg("solute") = 1., nb::arg("solvent") = 78.3, nb::arg("gamma") = gamma);
    }
    bind_born_results(cls);
}
} // namespace ATV::python
