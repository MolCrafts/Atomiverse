#pragma once
#include "semiempirical.h"

template <class Class>
void bind_gfn1_orbitals(Class& cls)
{
    using Method = Class::Type;
    if constexpr (requires { &Method::last_orbital_energies; })
    {
        cls.def(
               "last_orbital_energies",
               [](const Method& method) { return to_vector_array(method.last_orbital_energies()); },
               "Owned copy of all accepted spatial levels in ascending order [eV]. Empty before success, "
               "after failure or after an SCC control change.")
            .def("last_homo_lumo_gap", &Method::last_homo_lumo_gap,
                 "Gap [eV] at the integer alpha count before smearing. NaN without a spectrum or frontier pair.");
    }
}
