/// @file cpu/vibration/phonon.cpp
/// @brief cpu::vib::Phonon — supercell FD phonon driver run loop.

#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/units/frame.h"

#include <limits>

namespace ATV::cpu::vib
{

PhononResult Phonon::run(cpu::Frame& unit)
{
    const int n_unit = unit.nlocal();
    if (n_unit <= 0)
        throw std::invalid_argument("Phonon::run: unit cell has no atoms");

    // Check before expand_supercell multiplies the dimensions. Both the
    // row index and the 6N displacement counter must fit.
    if (n_unit > std::numeric_limits<int>::max() / 6 / na_ / nb_ / nc_)
        throw std::invalid_argument("Phonon: supercell exceeds the displacement index range");

    // Keep all displaced geometry and force writes private, even if an evaluator throws.
    auto work = units::needs_conversion(unit, this->units().name()) ? units::convert(unit, this->units().name())
                                                                    : cpu::Frame(unit);
    if (na_ != 1 || nb_ != 1 || nc_ != 1)
        work = expand_supercell(work, na_, nb_, nc_);

    const int n_atoms = work.nlocal();
    workspace_->allocate(n_atoms);

    const BigInt n_disp = BigInt{6} * n_atoms;
    setup_pass(work);
    for (BigInt d = 0; d < n_disp; ++d)
        step_once(d);

    // All rows are complete. Restore R0 and finalize without another force solve.
    using Phase = ATV::vib::Phase;
    for (const auto phase : {Phase::displace, Phase::diagonalize, Phase::thermochem, Phase::end_of_step})
        this->backend_->step_stage(ATV::slot_of(phase), n_disp);
    teardown_pass();

    last_result_.frequencies = workspace_->frequencies;
    last_result_.hessian = workspace_->hessian;
    last_result_.normal_modes = workspace_->normal_modes;
    last_result_.n_atoms = n_atoms;
    last_result_.n_unit = n_unit;
    last_result_.na = na_;
    last_result_.nb = nb_;
    last_result_.nc = nc_;
    last_result_.frequency_units = "cm^-1";
    last_result_.hessian_units = "eV/Angstrom^2";
    return last_result_;
}

} // namespace ATV::cpu::vib
