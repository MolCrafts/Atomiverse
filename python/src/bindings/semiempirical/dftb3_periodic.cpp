#include "dftb3_bindings.h"

void bind_dftb3_periodic(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3)
{
    using ATV::cpu::semiempirical::DFTB3;
    using ATV::cpu::semiempirical::DftbBoundary;
    using ATV::cpu::semiempirical::DftbSkSet;
    dftb3
        .def(nb::init<DftbSkSet, DftbBoundary, double>(), nb::arg("sk_set"), nb::arg("boundary"), nb::kw_only(),
             nb::arg("electronic_temperature"))
        .def("set_k_points", &DFTB3::set_k_points, nb::arg("sampling"),
             "Sample periodic threeob at 0 K with a MonkhorstPack mesh or a KPointList of nonnegative weights.")
        .def_prop_ro("k_points", &DFTB3::k_points, nb::rv_policy::copy, "Configured sampling, Gamma by default.");
}
