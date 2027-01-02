#pragma once
#include "gfn1_elements.h"
#include "gfn1_field.h"
#include "gfn1_orbitals.h"

template <class Class>
void bind_gfn1_identity(Class& cls)
{
    using Method = Class::Type;
    cls.def(nb::init<int, int, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
            nb::arg("electronic_temperature") = 0.)
        .def_prop_ro("charge", &Method::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &Method::multiplicity, "One plus the unpaired electron count. CUDA requires one.")
        .def_prop_ro("electronic_temperature", &Method::electronic_temperature, "Electronic temperature in kelvin.");
}
