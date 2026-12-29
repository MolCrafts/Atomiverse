/// @file cpu/vibration/phonon.cpp
/// @brief cpu::vib::Phonon — supercell FD phonon driver run loop.

#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/units/frame.h"

#include "atomiverse/cpu/vibration/internal/cartesian_finalize.h"

#include <cmath>
#include <utility>

namespace ATV::cpu::vib
{

PhononResult Phonon::run(cpu::Frame& unit)
{
    if (units::has_frame_units(unit) && units::frame_profile(unit) != this->units().name())
        return units::evaluate_in(unit, this->units().name(), [&](Frame& work) { return run(work); });

    const int n_unit = unit.nlocal();
    const int n_atoms = internal::supercell_atoms(n_unit, na_, nb_, nc_);

    // Work frame: expand when supercell > 1×1×1; else run in place on unit.
    const bool expanded = !(na_ == 1 && nb_ == 1 && nc_ == 1);
    cpu::Frame owned_sc(0);
    cpu::Frame* work = &unit;
    if (expanded)
    {
        owned_sc = expand_supercell(unit, na_, nb_, nc_);
        work = &owned_sc;
    }

    workspace_->allocate(n_atoms);

    const BigInt n_disp = BigInt{6} * n_atoms;
    setup_pass(*work);
    for (BigInt d = 0; d < n_disp; ++d)
        step_once(d);
    step_once(n_disp); // finalize: symmetrize, mass-weight, diagonalize
    teardown_pass();

    return publish(*workspace_, n_unit);
}

PhononResult Phonon::run_from_cartesian(const cpu::Frame& unit, xt::xtensor<double, 2> hessian_ev_ang2)
{
    const int n = internal::supercell_atoms(unit.nlocal(), na_, nb_, nc_);
    const auto dim = std::size_t{3} * n;
    if (hessian_ev_ang2.shape(0) != dim || hessian_ev_ang2.shape(1) != dim)
        throw std::invalid_argument("Expected a [3N,3N] Cartesian Hessian");
    for (std::size_t i = 0; i < dim; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            if (!std::isfinite(hessian_ev_ang2(i, j)) || hessian_ev_ang2(i, j) != hessian_ev_ang2(j, i))
            {
                throw std::invalid_argument("Cartesian Hessian must be finite and symmetric");
            }
        }
    }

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
    last_result_ = PhononResult{std::move(ws.frequencies),
                                std::move(ws.hessian),
                                std::move(ws.normal_modes),
                                ws.n_atoms,
                                n_unit,
                                na_,
                                nb_,
                                nc_};
    return last_result_;
}

} // namespace ATV::cpu::vib
