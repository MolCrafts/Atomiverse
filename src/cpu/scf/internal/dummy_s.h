#pragma once

#include "atomiverse/cpu/scf/rys_eri.h"

namespace ATV::cpu::scf::internal
{

// Unit zero-exponent s dummy shell: exp(-0·r²)·1 is the constant
// function 1, so a 4-center quartet with this shell on one ket slot evaluates
// the 3-center Coulomb integral (μν|P) exactly (the usual 3c2e construction).
// Coefficient 1, not normalized (a zero-exponent Gaussian has no
// finite norm); centered on its partner so every center difference the kernel
// forms is 0.
struct DummyS
{
    double zero = 0.0;
    double one = 1.0;
    native::ShellBlock block(const double center[3]) const
    {
        native::ShellBlock b{};
        b.n_prim = 1;
        b.alpha = &zero;
        b.coeff = &one;
        b.center[0] = center[0];
        b.center[1] = center[1];
        b.center[2] = center[2];
        b.l = 0;
        b.n_cart = 1;
        b.ao_start = 0;
        return b;
    }
};

} // namespace ATV::cpu::scf::internal
