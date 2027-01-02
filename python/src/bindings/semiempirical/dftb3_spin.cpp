#include "dftb3_bindings.h"

void bind_dftb3_spin(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3)
{
    using ATV::cpu::semiempirical::DFTB3;
    dftb3.def_prop_ro("multiplicity", &DFTB3::multiplicity, "Spin multiplicity 2S+1.")
        .def("set_spin", &DFTB3::set_spin, nb::arg("w_ha"), nb::arg("shell_resolved") = false,
             "Supply spin constants [Ha] for threeob open shells or triplet response, e.g. kDftbSpinConstantsPbeHa. "
             "Both use the outer-shell diagonal by default. Only open shells accept full shell matrices with "
             "shell_resolved=True. For open shells at positive temperature, each spin has its own Fermi level. "
             "last_occupations() lists all alpha levels followed by all beta levels for open shells. "
             "Open shells start with k3obHubbardDerivsHa and need a full molecular NeighborList in a driver.")
        .def_prop_ro("shell_resolved_spin", &DFTB3::shell_resolved_spin, "Separate s and p spin populations.")
        .def_prop_ro("spin_w_ha", &DFTB3::spin_w_ha, nb::rv_policy::copy, "Spin constants [Ha].")
        .def("last_mulliken_spin", &DFTB3::last_mulliken_spin, "Atomic alpha minus beta populations [e].");
}
