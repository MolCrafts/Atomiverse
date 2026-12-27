/// @file cpu/vibration/phonon.cpp
/// @brief cpu::vib::Phonon — supercell FD phonon driver run loop.

#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/units/frame.h"

#include <limits>
#include <utility>

namespace ATV {
namespace cpu {
namespace vib {

PhononResult Phonon::run(cpu::Frame& unit) {
    if (units::has_frame_units(unit)
        && units::frame_profile(unit) != this->units().name())
        return units::evaluate_in(unit, this->units().name(),
                                  [&](Frame& work) { return run(work); });
    if (na < 1 || nb < 1 || nc < 1)
        throw std::invalid_argument(
            "Phonon::run: supercell factors na,nb,nc must be ≥ 1");

    const int n_unit = unit.nlocal();
    if (n_unit <= 0)
        throw std::invalid_argument("Phonon::run: unit cell has no atoms");

    // Check before expand_supercell multiplies the dimensions. Both the
    // row index and the 6N displacement counter must fit.
    if (n_unit > std::numeric_limits<int>::max() / 6 / na / nb / nc)
        throw std::invalid_argument(
            "Phonon: supercell exceeds the displacement index range");

    // Work frame: expand when supercell > 1×1×1; else run in place on unit.
    const bool expanded = !(na == 1 && nb == 1 && nc == 1);
    cpu::Frame owned_sc(0);
    cpu::Frame* work = &unit;
    if (expanded) {
        owned_sc = expand_supercell(unit, na, nb, nc);
        work = &owned_sc;
    }

    const int n_atoms = work->nlocal();
    workspace_->allocate(n_atoms);

    const int n_disp = 6 * n_atoms;
    setup_pass(*work);
    const auto sweep = [&](double h) {
        workspace_->displacement = h;
        for (int d = 0; d < n_disp; ++d)
            step_once(d);
    };
    if (richardson_) {
        sweep(2 * displacement_);
        // Keep the coarse estimate in the unused mass-weighting buffer
        // until finalize. Both sweeps reference the same cached geometry.
        std::swap(workspace_->hessian, workspace_->hessian_mw);
    }
    sweep(displacement_);
    if (richardson_) {
        auto& fine = workspace_->hessian;
        const auto& coarse = workspace_->hessian_mw;
        for (std::size_t i = 0; i < fine.size(); ++i)
            fine.data()[i] += (fine.data()[i] - coarse.data()[i]) / 3;
    }
    step_once(n_disp); // finalize: symmetrize, mass-weight, diagonalize
    teardown_pass();

    last_result_.frequencies = workspace_->frequencies;
    last_result_.hessian = workspace_->hessian;
    last_result_.normal_modes = workspace_->normal_modes;
    last_result_.n_atoms = n_atoms;
    last_result_.n_unit = n_unit;
    last_result_.na = na;
    last_result_.nb = nb;
    last_result_.nc = nc;
    last_result_.frequency_units = "cm^-1";
    last_result_.hessian_units = "eV/Angstrom^2";
    return last_result_;
}

} // namespace vib
} // namespace cpu
} // namespace ATV
