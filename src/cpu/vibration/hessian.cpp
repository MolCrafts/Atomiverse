/// @file cpu/vibration/hessian.cpp
/// @brief cpu::vib::Hessian — constructor wiring and run() implementation.

#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "atomiverse/cpu/units/frame.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/cartesian_hessian.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/vibration/frequency_report.h"
#include "atomiverse/cpu/vibration/hessian_diagonalizer.h"
#include "atomiverse/cpu/vibration/internal/cartesian_finalize.h"
#include "atomiverse/cpu/vibration/normal_mode_writer.h"
#include "atomiverse/cpu/vibration/thermochem.h"

namespace ATV::cpu::vib
{

namespace
{

/// @brief Bind the driver-owned accumulator zeroing for the force phase.
///
/// Zeroing the force/energy accumulators is the hosting driver's job, never a
/// force source's: a source that zeroed would erase a co-bound source. Without
/// it an accumulating (`+=`) classical Potential integrates its forces across
/// the `2D` displacement passes and the central difference returns `k/2`
/// instead of the curvature `k`. Orders `-1000`/`-999` mirror `md::MD` and
/// `vib::Phonon`, so every driver's force slot has the same head.
///
/// Called from **every** construction path (`wire_full_chain_` and the
/// `WithoutAccumulator` ctor) exactly once, so the two wiring sites cannot
/// drift apart.
///
/// @param driver Driver to register the two Zero components into.
template <class Driver>
void wire_zeroing(Driver& driver)
{
    driver.on(ATV::vib::Phase::force).add(cpu::ZeroForces{}, -1000).add(cpu::ZeroEnergy{}, -999);
}

} // namespace

/// @brief Register the full vibrational-analysis component chain.
///
/// The components share the driver-owned workspace. On
/// `vib::Phase::diagonalize` the ordering is Symmetrize (-1) ->
/// MassWeighting (0) -> HessianDiagonalizer (+1); on `vib::Phase::thermochem`
/// the Thermochem Observer runs; on `vib::Phase::end_of_step` the
/// FrequencyReport (0) and NormalModeWriter (+1) Recorders run.
void Hessian::wire_full_chain_(HessianWorkspace* ws, double temperature, double pressure, int multiplicity,
                               int symmetry_number, const std::string& frequency_tsv,
                               const std::string& mode_xyz_prefix)
{
    this->set_units("metal");
    wire_zeroing(*this);
    // default_bindings → protected bind_defaults (no public Driver::add)
    this->bind_defaults(ReferenceGeometry{ws});
    this->bind_defaults(DisplaceStep{ws});
    this->bind_defaults(HessianAccumulator{ws});
    this->bind_defaults(Symmetrize{ws});
    this->bind_defaults(MassWeighting{ws});
    this->bind_defaults(HessianDiagonalizer{ws});
    this->bind_defaults(Thermochem{ws, temperature, pressure, multiplicity, symmetry_number});
    // Both analysis paths publish this result, even when the thermochemistry pass is skipped.
    last_result_.temperature = temperature;
    this->bind_defaults(FrequencyReport{ws, frequency_tsv});
    this->bind_defaults(NormalModeWriter{ws, mode_xyz_prefix});
}

Hessian::Hessian()
{
    // Default thermochemistry: standard conditions, closed-shell singlet.
    wire_full_chain_(workspace_.get(), 298.15, 1.01325, 1, 1, "frequencies.tsv", "mode");
}

Hessian::Hessian(double temperature, double pressure, int multiplicity, int symmetry_number)
{
    wire_full_chain_(workspace_.get(), temperature, pressure, multiplicity, symmetry_number, "frequencies.tsv", "mode");
}

Hessian::Hessian(double temperature, double pressure, int multiplicity, int symmetry_number,
                 const std::string& frequency_tsv, const std::string& mode_xyz_prefix)
{
    wire_full_chain_(workspace_.get(), temperature, pressure, multiplicity, symmetry_number, frequency_tsv,
                     mode_xyz_prefix);
}

Hessian::Hessian(WithoutAccumulator /*tag*/)
{
    // Test-only configuration: omit HessianAccumulator so the build-time
    // validation throws for the missing Capability::Hessian component.
    wire_zeroing(*this);
    this->bind_defaults(ReferenceGeometry{workspace_.get()});
    this->bind_defaults(DisplaceStep{workspace_.get()});
    this->bind_defaults(Symmetrize{workspace_.get()});
}

namespace
{
void require_molecular(const Frame& frame)
{
    if ((frame.has("atoms", "fixed") || frame.blocks.contains("fixed_axes")) &&
        cpu::internal::free_axes(frame).size() != std::size_t{3} * frame.nlocal())
        throw std::invalid_argument("For anchored coordinates use Hessian.run_partial(frame)");
}
} // namespace

PartialHessianResult Hessian::run_partial(cpu::Frame& frame)
{
    auto mobile = cpu::internal::free_axes(frame);
    if (mobile.empty() || mobile.size() == std::size_t{3} * frame.nlocal())
        throw std::invalid_argument("Set atoms.fixed or fixed_axes to leave both mobile and fixed coordinates");
    finite_difference_(frame, std::move(mobile));
    auto& ws = *workspace_;
    // A moved tensor may retain its shape without storage. Reset it for another run of the same size.
    return {std::move(ws.mobile),
            ws.n_atoms,
            std::exchange(ws.hessian, {}),
            std::exchange(ws.frequencies, {}),
            std::exchange(ws.normal_modes, {}),
            ws.n_imaginary};
}

void Hessian::finite_difference_(const cpu::Frame& frame, std::vector<std::size_t> mobile)
{
    if (frame.nlocal() < 1)
        throw std::invalid_argument("Hessian::run: empty frame");

    // The force passes own all their writes, including the evaluation at R0.
    // Unit conversion also works on a deep copy, without publishing it back.
    auto work = units::needs_conversion(frame, this->units().name()) ? units::convert(frame, this->units().name())
                                                                     : cpu::Frame(frame);
    // Size the shared workspace from the frame before the component loop
    // runs — no allocation happens inside any component launch().
    workspace_->allocate(frame.nlocal(), std::move(mobile));
    const double step = units::for_frame(this->units(), work).length_from_angstrom(kHessianStepAngstrom);
    const auto& axes = workspace_->mobile;
    const bool wraps = !axes.empty() && scan_pending_infra_().has_neighbor_list;
    const auto x = std::as_const(work).span(kAtom_x);
    const auto y = std::as_const(work).span(kAtom_y);
    const auto z = std::as_const(work).span(kAtom_z);
    auto next = axes.begin();
    for (int i = 0; i < work.nlocal(); ++i)
    {
        const std::array<double, 3> origin{x[i], y[i], z[i]};
        std::array<bool, 3> locked{};
        for (int d = 0; d < 3; ++d)
        {
            const double r = origin[d];
            if (!std::isfinite(r))
                throw std::invalid_argument("Hessian requires finite positions");
            if (!axes.empty() && (next == axes.end() || *next != std::size_t{3} * i + d))
            {
                locked[d] = true;
                continue;
            }
            if (!axes.empty())
                ++next;
            if (static_cast<StorageReal>(r + step) == r || static_cast<StorageReal>(r - step) == r)
                throw std::invalid_argument("Hessian displacement is too small for the position precision");
        }
        if (wraps && (locked[0] || locked[1] || locked[2]))
        {
            auto check = [&](std::array<double, 3> r) {
                work.box.wrap_into(r[0], r[1], r[2], nullptr);
                for (int d = 0; d < 3; ++d)
                {
                    if (locked[d] && r[d] != origin[d])
                        throw std::invalid_argument("Supply anchors invariant under neighbor wrapping");
                }
            };
            check(origin);
            // In a skew cell, wrapping a free direction may also shift a locked axis.
            if (work.box.is_orthorhombic())
                continue;
            for (int d = 0; d < 3; ++d)
            {
                if (locked[d])
                    continue;
                for (double sign : {-1., 1.})
                {
                    auto shifted = origin;
                    shifted[d] = static_cast<StorageReal>(origin[d] + sign * step);
                    check(shifted);
                }
            }
        }
    }

    const BigInt n_disp = workspace_->final_step();
    setup_pass(work);
    for (BigInt d = 0; d < n_disp; ++d)
        step_once(d);
    // The finalize pass: Symmetrize, MassWeighting and the diagonalizer run here;
    // DisplaceStep restores the equilibrium geometry.
    step_once(n_disp);
    teardown_pass();
}

HessianResult Hessian::run(cpu::Frame& frame)
{
    require_molecular(frame);
    finite_difference_(frame, {});
    const int n_atoms = frame.nlocal();

    // Publish the assembled, symmetrized Hessian, the vibrational
    // frequencies (MassWeighting + HessianDiagonalizer), and the harmonic
    // thermochemistry (Thermochem).
    last_result_.hessian = workspace_->hessian;
    last_result_.n_atoms = n_atoms;
    last_result_.units = "eV/Angstrom^2";
    last_result_.frequencies = workspace_->frequencies;
    last_result_.normal_modes = workspace_->normal_modes;
    last_result_.mass_amu = workspace_->mass_amu;
    last_result_.n_imaginary = workspace_->n_imaginary;
    last_result_.is_linear = workspace_->is_linear;
    last_result_.zpe = workspace_->zpe;
    last_result_.u_tot = workspace_->u_tot;
    last_result_.h_tot = workspace_->h_tot;
    last_result_.s_tot = workspace_->s_tot;
    last_result_.s_elec = workspace_->s_elec;
    last_result_.s_trans = workspace_->s_trans;
    last_result_.s_rot = workspace_->s_rot;
    last_result_.s_vib = workspace_->s_vib;
    last_result_.g_tot = workspace_->g_tot;
    last_result_.g_thermal = workspace_->g_thermal;
    return last_result_;
}

HessianResult Hessian::run_from_cartesian(cpu::Frame& frame, xt::xtensor<double, 2> hessian_ev_ang2)
{
    require_molecular(frame);
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(
            frame, "electronic", [&](Frame& native) { return run_from_cartesian(native, std::move(hessian_ev_ang2)); });
    }
    const int n = frame.nlocal();
    if (n < 1)
        throw std::invalid_argument("Hessian::run_from_cartesian: empty frame");
    ATV::internal::validate_cartesian_hessian(hessian_ev_ang2, std::size_t{3} * n);

    // Dedicated workspace so a prior / later FD run() is not disturbed.
    HessianWorkspace ws;
    ws.allocate(n);
    ws.hessian = std::move(hessian_ev_ang2);
    auto x = frame.span(kAtom_x);
    auto y = frame.span(kAtom_y);
    auto z = frame.span(kAtom_z);
    for (int i = 0; i < n; ++i)
    {
        const auto k = std::size_t{3} * i;
        ws.r0[k] = static_cast<double>(x[i]);
        ws.r0[k + 1] = static_cast<double>(y[i]);
        ws.r0[k + 2] = static_cast<double>(z[i]);
    }
    ws.r0_ready = true;

    internal::CartesianFinalize<HessianDiagonalizer> host{&ws};
    host.run_finalize(frame, n);

    last_result_.n_atoms = n;
    last_result_.units = "eV/Angstrom^2";
    last_result_.hessian = ws.hessian;
    last_result_.frequencies = ws.frequencies;
    last_result_.normal_modes = ws.normal_modes;
    last_result_.mass_amu = ws.mass_amu;
    last_result_.n_imaginary = ws.n_imaginary;
    last_result_.is_linear = ws.is_linear;
    // Thermo not run on this path.
    last_result_.zpe = 0.0;
    last_result_.u_tot = 0.0;
    last_result_.h_tot = 0.0;
    last_result_.s_tot = 0.0;
    last_result_.s_elec = 0.0;
    last_result_.s_trans = 0.0;
    last_result_.s_rot = 0.0;
    last_result_.s_vib = 0.0;
    last_result_.g_tot = 0.0;
    last_result_.g_thermal = 0.0;
    return last_result_;
}

} // namespace ATV::cpu::vib
