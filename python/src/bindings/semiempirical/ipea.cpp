/// @file python/src/bindings/semiempirical/ipea.cpp
/// @brief IPEA-xTB.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/ipea.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/ipea.cuh"
#endif

using namespace ATV;

void bind_ipea(nb::module_& m)
{
    using cpu::semiempirical::IPEA;
    nb::class_<IPEA, cpu::Component> ipea(
        m, "IPEA",
        "Restricted IPEA-xTB free energy at 300 K for H/B/C/N/O/F/Si/P/S/Cl/Br/I, including open shells. "
        "F has a diffuse 3s orbital. Cl, Br and I each have five valence-scaled d orbitals. "
        "The separate halogen-bond correction for Br or I with N, O, P or S is omitted. "
        "SCC failure raises RuntimeError. Call "
        "set_compute_vip or set_compute_vea for the vertical ionization energy or "
        "signed electron affinity at fixed geometry. Energy, charges, forces and SCC diagnostics describe the parent. "
        "Standalone calls register a full neighbor list. In a driver, set a cutoff larger than "
        "every unwrapped pair distance, including for displaced geometries. "
        "For isolated NVE dynamics pass the method to "
        "MD.set_evaluator, for vibrations to Hessian.set_evaluator, which "
        "copies the ground-state settings.");
    ipea.def(nb::init<int, int>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def_prop_ro("charge", &IPEA::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &IPEA::multiplicity, "Parent spin multiplicity 2S+1.")
        .def("set_compute_vip", &IPEA::set_compute_vip, nb::arg("enabled"),
             nb::arg("daughter_multiplicity") = nb::none(),
             "Choose parent multiplicity ±1 (default lower positive value). Omit when disabled. "
             "Also solve the ion with one electron less for the vertical ionization energy.")
        .def("set_compute_vea", &IPEA::set_compute_vea, nb::arg("enabled"),
             nb::arg("daughter_multiplicity") = nb::none(),
             "Choose parent multiplicity ±1 (default lower positive value). Omit when disabled. "
             "Also solve the ion with one electron more for the vertical electron affinity.")
        .def_prop_ro("vip_multiplicity", &IPEA::vip_multiplicity,
                     "Resolved daughter multiplicity or None when disabled.")
        .def_prop_ro("compute_vip", &IPEA::compute_vip, "Whether the ionization energy is computed.")
        .def_prop_ro("vea_multiplicity", &IPEA::vea_multiplicity,
                     "Resolved daughter multiplicity or None when disabled.")
        .def_prop_ro("compute_vea", &IPEA::compute_vea, "Whether the electron affinity is computed.")
        .def(
            "last_orbital_energies", [](const IPEA& method) { return to_vector_array(method.last_orbital_energies()); },
            "Copy of all parent spatial levels in ascending order [eV]. Empty before success, "
            "after failure or after an SCC control change.")
        .def(
            "last_occupations", [](const IPEA& method) { return to_vector_array(method.last_occupations()); },
            "Copy of the parent occupations [e], summed over both spins in energy order at 300 K.")
        .def("last_homo_lumo_gap", &IPEA::last_homo_lumo_gap,
             "Parent gap [eV] at the integer alpha count before smearing. NaN without a frontier pair.")
        .def(
            "last_dipole", [](const IPEA& method) { return to_vector_array(method.last_dipole()); },
            "Copy of the parent dipole (x, y, z) about the input origin in e·Bohr. "
            "Raises RuntimeError without a successful evaluation.")
        .def("last_vip", &IPEA::last_vip,
             "Vertical ionization energy in the units of last_energy(); NaN "
             "without compute_vip.")
        .def("last_vea", &IPEA::last_vea,
             "Vertical electron affinity in the units of last_energy(); NaN "
             "without compute_vea.");
    bind_scc_controls(ipea);
    bind_entries(ipea);
    bind_last_results(ipea);
    bind_last_bond_orders(ipea);
    bind_last_scc(ipea);
#ifdef ATV_HAS_CUDA
    using DeviceMethod = cuda::semiempirical::IPEA;
    nb::class_<DeviceMethod> gpu(m, "_CudaIPEA", "Isolated IPEA-xTB ground state at 300 K.");
    gpu.def(nb::init<int, int>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def_prop_ro("device", [](const DeviceMethod&) { return "cuda"; })
        .def_prop_ro("charge", &DeviceMethod::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &DeviceMethod::multiplicity, "Spin multiplicity 2S+1.");
    bind_scc_controls(gpu);
    bind_entries(gpu);
    bind_last_results(gpu);
    bind_last_scc(gpu);
#endif
}
