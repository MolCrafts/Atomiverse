#pragma once

#include "semiempirical.h"

#include "atomiverse/cpu/semiempirical/dftb3.h"

void bind_dftb3_charge(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3);
void bind_dftb3_periodic(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3);
void bind_dftb3_spin(nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3);
void bind_dftb3_third_order(nb::module_& m, nb::class_<ATV::cpu::semiempirical::DFTB3>& dftb3);
