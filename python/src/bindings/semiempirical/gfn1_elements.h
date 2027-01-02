#pragma once
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/gfn1.h"

inline constexpr char gfn1_description[] =
    "GFN1-xTB electronic Helmholtz free energy. F, Cl, Br and I require the cluster boundary "
    "and vacuum (no GBSA or ALPB). For elements by backend, see the [GFN1 roadmap row]"
    "(https://molcrafts.github.io/Atomiverse/roadmap/semiempirical/#3-extended-tight-binding-xtb)";

template <class Class>
void bind_gfn1_environment(Class& cls)
{
    using Method = Class::Type;
    if constexpr (std::is_same_v<Method, ATV::cpu::semiempirical::GFN1>)
    {
        bind_cell_stress(cls);
        cls.def(nb::init<int, int, double, ATV::cpu::semiempirical::DftbBoundary>(), nb::arg("charge"),
                nb::arg("multiplicity"), nb::arg("electronic_temperature"), nb::arg("boundary"))
            .def_prop_ro("boundary", &Method::boundary, "Isolated cluster or neutral periodic cell at Gamma.")
            .def("set_solvation", &Method::set_solvation, nb::arg("model").none(),
                 "Pass GBSA('water') for aqueous GBSA with the GFN1 fit. "
                 "Use an ALPB solvent during molecular SCC or None for vacuum. Both fits cover H/C/N/O/P/S.")
            .def_prop_ro("solvation", &Method::solvation, nb::rv_policy::copy,
                         "Independent copy of the solvent model or None for vacuum.")
            .def("last_solvation_energy", &Method::last_solvation_energy,
                 "Solvent free energy at the accepted density in Frame units.");
    }
}
