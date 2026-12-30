/// @file cpu/vibration/phonon.cpp
/// @brief cpu::vib::Phonon — supercell FD phonon driver run loop.

#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/core/internal/cartesian_hessian.h"
#include "atomiverse/cpu/units/frame.h"

#include "atomiverse/cpu/vibration/internal/cartesian_finalize.h"

#include <utility>

namespace ATV::cpu::vib
{

PhononResult Phonon::run(cpu::Frame& unit)
{
    const int n_unit = unit.nlocal();
    const int n_atoms = internal::supercell_atoms(n_unit, na_, nb_, nc_);

    // Keep all displaced geometry and force writes private, even if an evaluator throws.
    auto work = units::needs_conversion(unit, this->units().name()) ? units::convert(unit, this->units().name())
                                                                    : cpu::Frame(unit);
    if (na_ != 1 || nb_ != 1 || nc_ != 1)
        work = expand_supercell(work, na_, nb_, nc_);

    workspace_->allocate(n_atoms);

    const BigInt n_disp = BigInt{6} * n_atoms;
    setup_pass(work);
    for (BigInt d = 0; d < n_disp; ++d)
        step_once(d);

    // All rows are complete. Restore R0 and finalize without another force solve.
    using ATV::vib::Phase;
    for (const auto phase : {Phase::displace, Phase::diagonalize, Phase::thermochem, Phase::end_of_step})
        this->backend_->step_stage(ATV::slot_of(phase), n_disp);
    teardown_pass();

    return publish(*workspace_, n_unit);
}

PhononResult Phonon::run_from_cartesian(const cpu::Frame& unit, xt::xtensor<double, 2> hessian_ev_ang2)
{
    const int n = internal::supercell_atoms(unit.nlocal(), na_, nb_, nc_);
    ATV::internal::validate_cartesian_hessian(hessian_ev_ang2, std::size_t{3} * n);

    if (!unit.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument("Phonon: supply atoms.atomic_number for mass weighting");
    auto work = expand_supercell(unit, na_, nb_, nc_);
    HessianWorkspace ws;
    ws.allocate(n);
    ws.hessian = std::move(hessian_ev_ang2);
    internal::CartesianFinalize<PhononDiagonalizer> host(&ws, acoustic_sum_rule_);
    host.run_finalize(work, n);
    return publish(ws, unit.nlocal());
}

PhononResult Phonon::publish(HessianWorkspace& ws, int n_unit)
{
    // A moved tensor can keep its shape without storage. Reset the shape too
    // so a second run of the same size allocates its workspace correctly.
    last_result_ = PhononResult{std::exchange(ws.frequencies, {}),
                                std::exchange(ws.hessian, {}),
                                std::exchange(ws.normal_modes, {}),
                                ws.n_atoms,
                                n_unit,
                                na_,
                                nb_,
                                nc_,
                                acoustic_sum_rule_};
    return last_result_;
}

} // namespace ATV::cpu::vib
