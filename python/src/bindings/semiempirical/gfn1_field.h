#pragma once
#include "semiempirical.h"

template <class Class>
void bind_gfn1_field(Class& cls)
{
    using Method = Class::Type;
    if constexpr (requires { &Method::set_electric_field; })
    {
        cls.def("set_electric_field", &Method::set_electric_field, nb::arg("field"),
                "Apply a uniform field [Eh/(e Bohr)] at the input origin. Set (0, 0, 0) to disable.")
            .def_prop_ro("electric_field", &Method::electric_field, "Cartesian field [Eh/(e Bohr)], initially zero.");
    }
    if constexpr (requires { &Method::last_dipole; })
    {
        cls.def(
            "last_dipole", [](const Method& method) { return to_vector_array(method.last_dipole()); },
            "Converged molecular dipole about the input origin [e Bohr], x, y, z.");
    }
}
