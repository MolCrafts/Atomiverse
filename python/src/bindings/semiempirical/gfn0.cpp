/// @file python/src/bindings/semiempirical/gfn0.cpp
/// @brief GFN0-xTB.
#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/gfn0.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#endif

using namespace ATV;

void bind_gfn0(nb::module_& m)
{
    using cpu::semiempirical::GFN0;

    nb::class_<GFN0, cpu::Component> gfn0(
        m, "GFN0",
        "Non-SCC GFN0-xTB for isolated H/B/C/N/O/F/Si/P/S/Cl/Br/I molecules with restricted "
        "orbitals. The energy is the electronic Helmholtz free energy. Every evaluation "
        "replaces the atom charges with Hamiltonian EEQ charges (e). "
        "On Evaluate or Hessian register a NeighborList covering the entire molecule "
        "and at least 40 Bohr with "
        "positive skin or extra reach, e.g. NeighborList(22., 0.3) for water in metal units. "
        "Standalone calls and private QM models maintain their own lists.");
    gfn0.def(nb::init<int, int, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.)
        .def_prop_ro("device", [](const GFN0&) { return "cpu"; })
        .def_prop_ro("electronic_temperature", &GFN0::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("charge", &GFN0::charge, "Net molecular charge (e).")
        .def_prop_ro("multiplicity", &GFN0::multiplicity, "Spin multiplicity 2S+1.");
    bind_entries(gfn0);
    bind_last_results(gfn0);
    bind_last_thermal(gfn0);
    gfn0.def(
            "last_orbital_energies", [](const GFN0& method) { return to_vector_array(method.last_orbital_energies()); },
            "Copy of all spatial levels in ascending order [eV]. Empty before success or after failure.")
        .def("last_homo_lumo_gap", &GFN0::last_homo_lumo_gap,
             "Gap [eV] at the integer alpha count before smearing. NaN without a spectrum or frontier pair.");
#ifdef ATV_HAS_CUDA
    using Device = cuda::semiempirical::GFN0;
    nb::class_<Device> gpu(m, "_CudaGFN0", "Closed-shell molecular GFN0-xTB with integer occupations.");
    gpu.def(nb::init<int>(), nb::arg("charge") = 0)
        .def_prop_ro("device", [](const Device&) { return "cuda"; })
        .def_prop_ro("charge", &Device::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", [](const Device&) { return 1; })
        .def_prop_ro("electronic_temperature", [](const Device&) { return 0.; }, "Electronic temperature [K].");
    bind_entries(gpu);
    bind_last_results(gpu);
#endif
}
