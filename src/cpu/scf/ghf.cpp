/// @file cpu/scf/ghf.cpp
/// @brief GHF constructor defaults + occupation resolution. The shared driver
///        loop lives in mean_field_method.cpp (explicitly instantiated there).

#include "atomiverse/cpu/scf/ghf.h"

#include <stdexcept>
#include <string>

namespace ATV::cpu::scf
{

GHF::GHF(BasisSet basis_in, int n) : MeanFieldMethod<GHF>(basis_in, 0)
{
    spin_ = SpinType::Generalized;
    method_ = MeanFieldType::HF;
    if (n <= 0)
        throw std::invalid_argument("GHF: n_electrons must be > 0, got " + std::to_string(n));
    // The single spinor channel carries every electron.
    n_alpha_ = n;
    set_init_guess(InitGuess::Hcore);
    set_damping(0.7);
    set_diis(6, 5);
    set_convergence(1e-8);
    set_compute_force(false);
}

void GHF::set_guess_spin_rotation(double angle)
{
    if (!std::isfinite(angle))
        throw std::invalid_argument("GHF::set_guess_spin_rotation: angle must be finite");
    guess_spin_rotation_ = angle;
}

} // namespace ATV::cpu::scf
