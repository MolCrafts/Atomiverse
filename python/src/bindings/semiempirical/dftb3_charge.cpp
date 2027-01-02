#include "dftb3_bindings.h"

void bind_dftb3_charge(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3)
{
    using ATV::cpu::semiempirical::DFTB3;
    using ATV::cpu::semiempirical::DftbBoundary;
    using ATV::cpu::semiempirical::DftbSkSet;
    dftb3.def(nb::init<DftbSkSet, int, int>(), nb::arg("sk_set"), nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def(nb::init<DftbSkSet, DftbBoundary, int, int>(), nb::arg("sk_set"), nb::arg("boundary"),
             nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def(nb::init<DftbSkSet, int, int, double>(), nb::arg("sk_set"), nb::arg("charge") = 0,
             nb::arg("multiplicity") = 1, nb::kw_only(), nb::arg("electronic_temperature"))
        .def_prop_ro("charge", &DFTB3::charge, "Total molecular charge in e. Positive removes electrons.");
}
