#include "dftb3_bindings.h"

void bind_dftb3_spin(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3)
{
    using ATV::cpu::semiempirical::DFTB3;
    dftb3.def_prop_ro("multiplicity", &DFTB3::multiplicity, "Spin multiplicity 2S+1.")
        .def("set_spin", &DFTB3::set_spin, nb::arg("w_ha"), nb::arg("shell_resolved") = false,
             "For open-shell threeob molecules at 0 K, supply spin constants [Ha], e.g. kDftbSpinConstantsPbeHa. "
             "Use the outer-shell diagonal by default or full shell matrices with shell_resolved=True. "
             "Open shells start with k3obHubbardDerivsHa and need a full molecular NeighborList in a driver.")
        .def_prop_ro("shell_resolved_spin", &DFTB3::shell_resolved_spin, "Separate s and p spin populations.")
        .def_prop_ro("spin_w_ha", &DFTB3::spin_w_ha, nb::rv_policy::copy, "Spin constants [Ha].")
        .def("last_mulliken_spin", &DFTB3::last_mulliken_spin, "Atomic alpha minus beta populations [e].");
}
