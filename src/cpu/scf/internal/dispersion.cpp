/// @file cpu/scf/internal/dispersion.cpp
/// @brief D4 force addition shared by mean-field and post-HF gradients.

#include "atomiverse/cpu/scf/internal/dispersion.h"

#include <cstddef>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/dftd4.h"

namespace ATV::cpu::scf::internal
{

void add_dispersion_forces(const Frame& frame, const std::optional<D4>& dispersion, GradientResult& gr)
{
    if (!dispersion)
        return;
    const auto f_disp = dispersion->calc_forces(frame);
    const int natm = static_cast<int>(gr.forces.shape()[0]);
    if (static_cast<int>(f_disp.size()) != natm)
    {
        throw std::runtime_error("add_dispersion_forces: the dispersion evaluator returned " +
                                 std::to_string(f_disp.size()) + " force triples for " + std::to_string(natm) +
                                 " atoms");
    }
    for (int A = 0; A < natm; ++A)
    {
        for (int d = 0; d < 3; ++d)
        {
            gr.forces(A, d) += units::convert(f_disp[static_cast<std::size_t>(A)][static_cast<std::size_t>(d)],
                                              units::Force::HartreePerBohr, units::Force::eVPerAngstrom);
        }
    }
}

} // namespace ATV::cpu::scf::internal
