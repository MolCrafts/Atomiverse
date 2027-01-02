/// @file python/src/bindings/semiempirical/gfn1.cpp
/// @brief GFN1-xTB.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/gfn1.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#endif

using namespace ATV;

namespace
{

template <class Method, class... Base>
void bind_method(nb::module_& m, const char* name, const char* device)
{
    nb::class_<Method, Base...> cls(
        m, name,
        "GFN1-xTB electronic Helmholtz free energy. F, Cl, Br and I require the cluster boundary "
        "and vacuum (no GBSA or ALPB). For elements by backend, see the [GFN1 roadmap row]"
        "(https://molcrafts.github.io/Atomiverse/roadmap/semiempirical/#3-extended-tight-binding-xtb)");
    cls.def_prop_ro("device", [device](const Method&) { return device; })
        .def(nb::init<int, int, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.)
        .def_prop_ro("charge", &Method::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &Method::multiplicity, "One plus the unpaired electron count. CUDA requires one.")
        .def_prop_ro("electronic_temperature", &Method::electronic_temperature, "Electronic temperature in kelvin.");
    bind_scc_controls(cls);
    bind_entries(cls);
    bind_last_results(cls);
    bind_last_scc(cls);
    bind_last_thermal(cls);
    if constexpr (std::is_same_v<Method, cpu::semiempirical::GFN1>)
    {
        cls.def(
            "last_dipole", [](const Method& method) { return to_vector_array(method.last_dipole()); },
            "Converged molecular dipole about the input origin [e Bohr], x, y, z.");
        bind_last_bond_orders(cls);
        bind_cell_stress(cls);
        cls.def(nb::init<int, int, double, cpu::semiempirical::DftbBoundary>(), nb::arg("charge"),
                nb::arg("multiplicity"), nb::arg("electronic_temperature"), nb::arg("boundary"))
            .def_prop_ro("boundary", &Method::boundary, "Isolated cluster or neutral periodic cell at Gamma.")
            .def("set_solvation", &Method::set_solvation, nb::arg("model").none(),
                 "Pass GBSA('water') for aqueous GBSA with the GFN1 fit. "
                 "Use an ALPB solvent during molecular SCC or None for vacuum. Both fits cover H/C/N/O/P/S.")
            .def_prop_ro("solvation", &Method::solvation, nb::rv_policy::copy,
                         "Independent copy of the solvent model or None for vacuum.")
            .def("last_solvation_energy", &Method::last_solvation_energy,
                 "Solvent free energy at the accepted density in Frame units.");
        cls.def("set_electric_field", &Method::set_electric_field, nb::arg("field"),
                "Apply a uniform field [Eh/(e Bohr)] at the input origin. Set (0, 0, 0) to disable.")
            .def_prop_ro("electric_field", &Method::electric_field, "Cartesian field [Eh/(e Bohr)], initially zero.");
        cls.def(
               "last_orbital_energies",
               [](const Method& method) { return to_vector_array(method.last_orbital_energies()); },
               "Owned copy of all accepted spatial levels in ascending order [eV]. Empty before success, "
               "after failure or after an SCC control change.")
            .def("last_homo_lumo_gap", &Method::last_homo_lumo_gap,
                 "Gap [eV] at the integer alpha count before smearing. NaN without a spectrum or frontier pair.");
    }
}

} // namespace

void bind_gfn1(nb::module_& m)
{
    bind_method<cpu::semiempirical::GFN1, cpu::Component>(m, "GFN1", "cpu");
#ifdef ATV_HAS_CUDA
    bind_method<cuda::semiempirical::GFN1>(m, "_CudaGFN1", "cuda");
#endif
}
