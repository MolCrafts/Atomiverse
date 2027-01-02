#include "dftb3_bindings.h"

void bind_dftb3_third_order(nb::module_& m, nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3)
{
    using ATV::cpu::semiempirical::DFTB3;
    using ATV::cpu::semiempirical::DftbThirdOrder;
    nb::enum_<DftbThirdOrder>(m, "DftbThirdOrder")
        .value("full", DftbThirdOrder::full, "On-site and off-site cubic terms.")
        .value("diagonal", DftbThirdOrder::diagonal, "On-site cubic terms only.");
    dftb3
        .def("set_third_order", &DFTB3::set_third_order, nb::arg("order"),
             "Select full (default) or diagonal third order for 3ob. Hydrogen damping is independent.")
        .def_prop_ro("third_order", &DFTB3::third_order, "Cubic charge approximation.");
    bind_cell_stress(dftb3);
}
