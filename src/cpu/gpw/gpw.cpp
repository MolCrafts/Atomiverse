/// @file src/cpu/gpw/gpw.cpp
/// @brief `GpwDft`: validation, Frame entries, nested runs and the
///        self-consistency loop. The solvers are in `internal/scf_paths.h`.

#include "atomiverse/cpu/gpw/gpw.h"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include "atomiverse/cpu/gpw/internal/fft_cache.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_stress.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/local_pp.h"
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include "atomiverse/cpu/gpw/internal/scf_paths.h"
#include "atomiverse/cpu/gpw/internal/stage_timer.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::gpw
{

using internal::GpwAtom;
using linalg::RealMatrix;

void internal::GpwWorkspace::apply_d2(pw::internal::DispersionTerm term, GpwResult& result)
{
    result.e_disp += term.energy_ha;
    result.energy_ha += term.energy_ha;
    d2_forces = std::move(term.forces_ha_bohr);
    d2_virial = term.virial_ha;
}

namespace
{

/// Gives a variable another value for the lifetime of the object.
template <class T>
class ScopedValue
{
  public:
    ScopedValue(T& variable, T value) : variable_(variable), saved_(std::exchange(variable, value)) {}
    ~ScopedValue() { variable_ = saved_; }
    ScopedValue(const ScopedValue&) = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

  private:
    T& variable_;
    T saved_;
};

/// Martyna-Tuckerman boundaries assume that the cell contains the charge
/// density. The collocation does not wrap in this mode: it clips a Gaussian
/// near a face, and the forces get a large spurious boundary term while the
/// energy still looks plausible. The margin is a fraction of the edge, so that
/// the check does not depend on the basis.
void require_margin(const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell)
{
    constexpr double kMarginFraction = 0.15;
    for (std::size_t d = 0; d < 3; ++d)
    {
        const double margin = kMarginFraction * cell[d];
        for (std::size_t a = 0; a < atoms.size(); ++a)
        {
            const double p = atoms[a].pos[d];
            if (!(p < margin || p > cell[d] - margin))
                continue;
            throw std::invalid_argument(
                "GpwDft::build: nonperiodic (Martyna-Tuckerman) boundaries require the system to sit inside "
                "the cell, but atom " +
                std::to_string(a) + " has axis " + std::to_string(d) + " coordinate " + std::to_string(p) +
                " Bohr, outside the allowed [" + std::to_string(margin) + ", " + std::to_string(cell[d] - margin) +
                "] Bohr window (cell edge " + std::to_string(cell[d]) +
                " Bohr). Centre the molecule in the cell or enlarge the cell");
        }
    }
}

} // namespace

void GpwDft::build_atoms_(const std::vector<GpwAtom>& reference)
{
    if (treatment_ == DensityTreatment::GAPW)
        throw std::logic_error("Frozen GAPW supports only calc_energy(frame)");
    if (reference.empty())
        throw std::invalid_argument("GpwDft::build: empty atom set (nothing to solve)");
    validate_combination();
    require_plus_u_shells(reference);
    derive_occupation(reference, /*validate_spin=*/true);
    for (std::size_t d = 0; d < 3; ++d)
    {
        if (!(cell_[d] > 0.0))
        {
            throw std::invalid_argument("GpwDft::build: cell edge " + std::to_string(d) + " must be > 0 Bohr (got " +
                                        std::to_string(cell_[d]) + ")");
        }
    }
    if (nonperiodic())
        require_margin(reference, cell_);
    built_ = true;
}

std::vector<std::size_t> GpwResult::fixed_rks_columns() const
{
    if (!eps_k_beta.empty() || !f_k.empty())
        return {};
    if (C_occ_k.size() != eps_k.size() || C_k.size() != eps_k.size())
        throw std::logic_error("GPW: inconsistent fixed RKS mesh sizes");
    std::vector<std::size_t> counts;
    counts.reserve(eps_k.size());
    for (std::size_t i = 0; i < eps_k.size(); ++i)
    {
        const auto rows = C_k[i].shape(0);
        const auto size = C_occ_k[i].size();
        if (!rows || size % rows || size / rows > eps_k[i].size() || C_k[i].shape(1) != eps_k[i].size())
            throw std::logic_error("GPW: inconsistent fixed RKS orbital dimensions");
        counts.push_back(size / rows);
    }
    return counts;
}

GpwDft::GpwDft(std::vector<Kind> kinds, xc::XCType xc) : GpwParameters(std::move(kinds), 280.0, xc, {}, 4) {}

GpwDft::GpwDft(std::vector<Kind> kinds, double cutoff_ry, xc::XCType xc, std::vector<double> subgrid_cutoffs_ry,
               DensityTreatment treatment)
    : GpwParameters(std::move(kinds), cutoff_ry, xc, std::move(subgrid_cutoffs_ry)), treatment_(treatment)
{
}

GpwDft::GpwDft(const GpwParameters& parameters, const std::array<double, 3>& cell)
    : GpwParameters(parameters), cell_(cell)
{
}

GpwDft::~GpwDft() = default;
// NOLINTNEXTLINE(bugprone-exception-escape,*-noexcept-move-operations,performance-noexcept-move-constructor): a bound driver refuses the move
GpwDft::GpwDft(GpwDft&&) = default;

GpwResult& GpwDft::run_atoms_(const Frame* source_frame, std::vector<GpwAtom> atoms, const RealMatrix* guess_C,
                              const RealMatrix* guess_P, const RealMatrix* guess_P_beta,
                              const std::vector<linalg::CplxMatrix>* guess_P_k,
                              const std::vector<linalg::CplxMatrix>* guess_P_k_beta)
{
    if (treatment_ == DensityTreatment::GAPW)
        throw std::logic_error("Frozen GAPW provides no orbitals");
    if (solving_)
        throw std::logic_error("GpwDft: reentrant SCF execution is forbidden");
    const ScopedValue<bool> solving(solving_, true);
    if (!built_)
    {
        throw std::logic_error("GpwDft::calc_energy called before build() — validate the "
                               "configuration first (no silent auto-build)");
    }
    validate_combination();
    require_plus_u_shells(atoms);
    derive_occupation(atoms, /*validate_spin=*/true);
    check_guesses_({guess_C, guess_P, guess_P_beta}, {guess_P_k, guess_P_k_beta});
    const bool kpath = uses_kpath();
    const bool multigrid = ngrids() > 1;
    using internal::GpwGridTables;
    auto tables = GpwGridTables::none;
    if (kpath && !local_pp_on_grid())
    {
        tables = GpwGridTables::screened_products;
    }
    else if (multigrid || nonperiodic())
    {
        tables = GpwGridTables::products;
    }
    else if (!kpath)
    {
        tables = is_uks() ? GpwGridTables::compact : GpwGridTables::panels;
    }
    auto geometry = std::make_unique<internal::GpwGeometry>(
        std::move(atoms), cell_, cutoff_ry(), eps_default(), !nonperiodic(), tables, multigrid ? ngrids() : 1,
        multigrid ? rel_cutoff() : cutoff_ry(), progression_factor(), subgrid_cutoffs_ry(), commensurate(),
        mt_wrap_products());
    if (kpath)
    {
        geometry->assemble_bloch_grid(electronic::sample_kpoints(k_points()), eps_default(),
                                      internal::BlochLayout::panels);
        geometry->products.group_images(geometry->bloch_cell_phases, geometry->ao.basis);
    }
    internal::GpwWorkspace workspace;
    auto result = run_impl_(*geometry, workspace, {guess_C, guess_P, guess_P_beta}, {guess_P_k, guess_P_k_beta});
    const auto* d2 = std::get_if<ATV::pw::D2>(&dispersion());
    if (d2 != nullptr && source_frame != nullptr)
    {
        // A round trip through Bohr can move a pair across the inclusive cutoff.
        workspace.apply_d2(internal::periodic_d2(*source_frame, *d2), result);
    }
    else if (d2 != nullptr)
    {
        // Finite-difference probes supply displaced atoms directly in Bohr.
        Frame sites(static_cast<int>(geometry->atoms.size()));
        constexpr double ang = units::kBohrInAngstrom;
        sites.box = Box::orthorhombic(cell_[0] * ang, cell_[1] * ang, cell_[2] * ang);
        for (int i = 0; i < sites.nlocal(); ++i)
        {
            const auto& atom = geometry->atoms[i];
            sites.span(kAtom_atomic_number)[i] = atom.z;
            sites.span(kAtom_x)[i] = atom.pos[0] * ang;
            sites.span(kAtom_y)[i] = atom.pos[1] * ang;
            sites.span(kAtom_z)[i] = atom.pos[2] * ang;
        }
        workspace.apply_d2(internal::periodic_d2(sites, *d2), result);
    }
    result_ = std::move(result);
    solved_revision_ = revision();
    workspace_ = std::move(workspace);
    geometry_ = std::move(geometry);
    return result_;
}

void GpwDft::check_guesses_(const internal::GammaGuess& gamma, const internal::BlochGuess& bloch) const
{
    const bool gamma_density = gamma.P != nullptr || gamma.P_beta != nullptr;
    const bool bloch_density = bloch.P != nullptr || bloch.P_beta != nullptr;
    if (uses_kpath() ? gamma_density : bloch_density)
    {
        throw std::invalid_argument("GpwDft::calc_energy: a k-point sampling takes one density guess per k point "
                                    "(guess_P_k), and the Γ point takes a real one (guess_P)");
    }
    const auto check_spins = [&](bool alpha, bool beta) {
        if (is_uks() && alpha != beta)
            throw std::invalid_argument("GpwDft::calc_energy: a density guess with two spins needs both of them");
        if (!is_uks() && beta)
            throw std::invalid_argument("GpwDft::calc_energy: a closed shell takes the total density and no beta one");
    };
    check_spins(gamma.P != nullptr, gamma.P_beta != nullptr);
    check_spins(bloch.P != nullptr, bloch.P_beta != nullptr);
}

GpwResult GpwDft::run_impl_(const internal::GpwGeometry& geometry, internal::GpwWorkspace& workspace,
                            const internal::GammaGuess& gamma, const internal::BlochGuess& bloch)
{
    const auto& [atoms, cell, grid] = std::tie(geometry.atoms, geometry.cell, geometry.grid);
    // The first gradient on the grid would otherwise pay for these buffers.
    if (is_gga(xc()))
        R2cFft::for_shape(grid.n[0], grid.n[1], grid.n[2]).ensure_components();

    internal::StageTimer timer("[gpw setup]");
    internal::IonicTerms ions;
    ions.density =
        internal::ionic_density(grid, atoms, !nonperiodic(), local_pp_on_grid() ? &ions.local_potential : nullptr);
    ions.self_energy = internal::core_self_energy(atoms);
    ions.overlap_energy = internal::core_overlap_energy(atoms, cell.data(), !nonperiodic());
    // Terms that follow the density are added after the solve.
    if (!internal::needs_volumes(dispersion()))
        ions.dispersion = internal::geometry_dispersion_energy(atoms, cell, !nonperiodic(), dispersion());
    timer.mark("ions");

    const internal::ScfDrive scf = [this](const internal::ScfSteps& steps, GpwResult& result) {
        return drive_path_diis_(steps, result);
    };
    const internal::OtDrive ot = [this](OtMeasure measure, OtUpdate update, GpwResult& result) {
        return drive_path_ot_(std::move(measure), std::move(update), result);
    };
    if (uses_kpath())
        return internal::solve_kpoints(geometry, *this, ions, workspace, bloch, scf, ot);
    return internal::solve_gamma(geometry, *this, ions, workspace, gamma, step_limit_(), scf, ot);
}

RealMatrix GpwDft::overlap_atoms_(const std::vector<GpwAtom>& atoms) const
{
    if (!built_)
    {
        throw std::logic_error("GpwDft::overlap called before build() — validate the "
                               "configuration first (no silent auto-build)");
    }
    if (uses_kpath())
    {
        throw std::invalid_argument("GpwDft::overlap: this configuration solves on the k-point path "
                                    "and has no real Γ overlap — use overlap_k instead");
    }
    const internal::GpwAoBasis ao(atoms, cell_.data(), !nonperiodic(), eps_default());
    return internal::gamma_overlap(ao, cell_.data(), !nonperiodic());
}

std::vector<linalg::CplxMatrix> GpwDft::overlap_k_atoms_(const std::vector<GpwAtom>& atoms) const
{
    if (!built_)
    {
        throw std::logic_error("GpwDft::overlap_k called before build() — validate the "
                               "configuration first (no silent auto-build)");
    }
    if (!uses_kpath())
    {
        throw std::invalid_argument("GpwDft::overlap_k: this configuration solves at Γ — "
                                    "use the Γ overlap instead");
    }
    const internal::GpwAoBasis setup(atoms, cell_.data(), !nonperiodic(), eps_default());
    std::vector<linalg::CplxMatrix> S_k;
    std::vector<linalg::CplxMatrix> T_k;
    internal::build_overlap_kinetic_k(setup.basis, setup.radii, cell_.data(), setup.mimg, internal::kBuildScreen,
                                      electronic::sample_kpoints(k_points()), S_k, T_k,
                                      local_pp_on_grid() ? 0 : eps_default());
    return S_k;
}

// ── GpwDft — Frame entries ──────────────────────────────────────────────────

void GpwDft::set_gapw_augmentation(std::vector<GapwKind> kinds, int radial_points, GapwTerm term)
{
    if (treatment_ != DensityTreatment::GAPW)
        throw std::invalid_argument("Select density_treatment='GAPW' for frozen one-center projections");
    gapw_ = GapwAugmentation(std::move(kinds), radial_points, term);
    built_ = false;
    result_ = {};
}

template <class Input>
GpwResult& GpwDft::calc_gapw_(Input& frame)
{
    if (ATV::gpw::xdm_references(dispersion()))
        throw std::invalid_argument("Density-derived XDM needs orbitals unavailable in frozen GAPW");
    if (!built_ || !gapw_)
        throw std::logic_error("Call build(frame) before evaluating frozen GAPW");
    if (uses_kpath() || is_uks())
        throw std::invalid_argument("Frozen GAPW needs a spin-summed Gamma projection");
    result_.energy_ha = gapw_->calc_energy(frame);
    result_.gapw_centers = gapw_->centers();
    result_.xc_centers = gapw_->xc_centers();
    if (gapw_->term() == GapwTerm::pbe_xc)
        result_.e_xc = result_.energy_ha;
    return result_;
}

void GpwDft::build(const Frame& reference)
{
    // A previous SCF cannot qualify a newly built reference for correlation.
    internal::GpwDftAccess::invalidate_reference(*this);
    if (treatment_ == DensityTreatment::GAPW)
    {
        built_ = false;
        if (!gapw_)
            throw std::invalid_argument("Call set_gapw_augmentation with one GapwKind per species before build");
        if (!reference.blocks.contains("gapw") || reference.block("atoms").unset("tag") || !reference.nlocal())
            throw std::invalid_argument("Supply tagged atoms and a frozen gapw block");
        const auto species = reference.span(kAtom_atomic_number);
        for (int i = 0; i < reference.nlocal(); ++i)
        {
            if (std::ranges::find(gapw_->kinds(), species[i], &GapwKind::atomic_number) == gapw_->kinds().end())
                throw std::invalid_argument("Supply a GapwKind for every atomic_number");
        }
        built_ = true;
        return;
    }
    if (units::needs_conversion(reference, "electronic"))
    {
        const auto native = units::convert(reference, "electronic");
        build(native);
        return;
    }

    cell_ = internal::cell_from_box(reference.box);
    const std::vector<GpwAtom> atoms = internal::GpwDftAccess::atoms_from_frame(*this, reference);
    build_atoms_(atoms);
}

GpwResult& GpwDft::calc_energy(const Frame& frame)
{
    if (treatment_ == DensityTreatment::GAPW)
        return calc_gapw_(frame);
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto native = units::convert(frame, "electronic");
        return calc_energy(native);
    }

    if (solving_)
        throw std::logic_error("GpwDft: reentrant SCF execution is forbidden");
    if (host_runtime_)
        throw std::logic_error("GpwDft: standalone entry while mounted on a parent Runtime");
    if (!built_)
    {
        throw std::logic_error("GpwDft::calc_energy called before build(frame) — validate the "
                               "configuration first (no silent auto-build)");
    }
    // A failed solve must not leave old orbitals usable with the new cell.
    internal::GpwDftAccess::invalidate_reference(*this);
    cell_ = internal::cell_from_box(frame.box);
    return run_atoms_(&frame, internal::GpwDftAccess::atoms_from_frame(*this, frame));
}

GpwResult& GpwDft::calc_energy(Frame& frame)
{
    if (treatment_ == DensityTreatment::GAPW)
        return calc_gapw_(frame);
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](Frame& native) -> GpwResult& { return calc_energy(native); });
    }

    GpwResult& res = calc_energy(std::as_const(frame));
    frame.meta.get(kEnergy) = res.energy_ha * units::kHartreeInEv;
    return res;
}

GpwResult& GpwDft::calc_forces(Frame& frame)
{
    if (treatment_ == DensityTreatment::GAPW)
        throw std::logic_error("Frozen GAPW supports only calc_energy(frame)");
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](Frame& native) -> GpwResult& { return calc_forces(native); });
    }

    GpwResult& res = calc_energy(std::as_const(frame));
    if (!res.converged)
    {
        throw std::runtime_error("GpwDft::calc_forces: SCF did not converge — raise max_iter or "
                                 "loosen "
                                 "tol; forces at an unconverged density are not a gradient");
    }
    const std::vector<std::array<double, 3>> F = internal::gpw_forces_from_scf(*geometry_, *this, res, workspace_);
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
    {
        const auto& f = F[static_cast<std::size_t>(i)];
        fx[i] = f[0] * units::kHartreePerBohrInEvPerAngstrom;
        fy[i] = f[1] * units::kHartreePerBohrInEvPerAngstrom;
        fz[i] = f[2] * units::kHartreePerBohrInEvPerAngstrom;
    }
    frame.meta.get(kEnergy) = res.energy_ha * units::kHartreeInEv;
    return res;
}

// ── GpwDft — nested Born–Oppenheimer mount ──────────────────────────────────

void GpwDft::build_on(cpu::Runtime& rt)
{
    if (treatment_ == DensityTreatment::GAPW)
        throw std::logic_error("Frozen GAPW supports only calc_energy(frame)");
    if (host_runtime_ && host_runtime_ != &rt)
        throw std::logic_error("GpwDft: already nested on another Runtime");
    if (!rt.has_frame())
    {
        throw std::logic_error("GpwDft::build_on: the parent Runtime has no "
                               "Frame; mount the method in a driver that has "
                               "bound one (Driver::build / run)");
    }
    build(rt.frame());
    host_runtime_ = &rt;
    this->mutation_lock_ = &rt.dispatch_active();
}

void GpwDft::destroy_on(cpu::Runtime& rt)
{
    if (host_runtime_ == &rt)
    {
        host_runtime_ = nullptr;
        this->mutation_lock_ = nullptr;
    }
}

BigInt GpwDft::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (nested_active_)
        throw std::logic_error("GpwDft: reentrant nested SCF is forbidden");
    if (!host_runtime_ || ctx.exec.runtime != host_runtime_ || !host_runtime_->has_frame() ||
        &host_runtime_->frame() != &frame)
        throw std::logic_error("GpwDft: nested entry requires its matching parent Runtime/Frame");
    if (budget == 0 && max_iter() != 0)
    {
        throw std::invalid_argument("GpwDft: zero nested budget requires max_iter==0 warm "
                                    "fixed-density mode");
    }
    internal::refuse_serial_replicas(ctx);
    const bool warm_start = has_reference_();
    result_.converged = false;
    // Variable-cell paths write the cell between launches; re-read it.
    cell_ = internal::cell_from_box(frame.box);
    const std::vector<GpwAtom> atoms = internal::GpwDftAccess::atoms_from_frame(*this, frame);
    const bool want_stress =
        ctx.exec.stress_requested && (ctx.exec.runtime != nullptr) && ctx.exec.runtime->stress_consumed();

    // Warm start from the previous converged density. The guesses are copied:
    // the run overwrites `result_` in place.
    const bool uks = is_uks();
    const bool gamma = result_.n_kpts == 0;
    const auto n_kpts = static_cast<std::size_t>(result_.n_kpts);
    const bool density = warm_start && gamma && result_.P.size() > 0 && (!uks || result_.P_beta.size() > 0);
    const bool bloch_density =
        warm_start && !gamma && result_.P_k.size() == n_kpts && (!uks || result_.P_k_beta.size() == n_kpts);
    const auto copy_if = [](bool use, const auto& guess) { return use ? std::optional(guess) : std::nullopt; };
    const auto pointer = [](const auto& guess) { return guess ? &*guess : nullptr; };
    const auto C = copy_if(gamma && result_.C.size() > 0, result_.C);
    const auto P = copy_if(density, result_.P);
    const auto P_beta = copy_if(density && uks, result_.P_beta);
    const auto P_k = copy_if(bloch_density, result_.P_k);
    const auto P_k_beta = copy_if(bloch_density && uks, result_.P_k_beta);
    {
        const ScopedValue<bool> nested(nested_active_, true);
        const ScopedValue<int> limit(nested_budget_, ATV::detail::iteration_cap(budget));
        run_atoms_(&frame, atoms, pointer(C), pointer(P), pointer(P_beta), pointer(P_k), pointer(P_k_beta));
    }
    const GpwResult& res = result_;
    // A smaller budget than max_iter asks for the truncated energy.
    if (budget < 0 || budget >= max_iter())
        internal::require_converged(res, max_iter());
    // Prepare every requested derivative before publishing any Frame channel.
    // A truncated solve never triggers a second SCF to manufacture a payload.
    std::vector<std::array<double, 3>> forces;
    std::array<double, 6> sigma{};
    if (ctx.exec.forces_requested)
    {
        const bool gamma_payload = res.converged && res.P.size() > 0 && res.C.size() > 0 && !res.eps.empty();
        const bool k_payload = res.converged && res.n_kpts > 0 && static_cast<int>(res.C_occ_k.size()) == res.n_kpts &&
                               static_cast<int>(res.eps_k.size()) == res.n_kpts;
        if (!gamma_payload && !k_payload)
        {
            throw std::runtime_error("GpwDft: nested forces require a converged orbital payload "
                                     "from the current SCF");
        }
        forces = internal::gpw_forces_from_scf(*geometry_, *this, res, workspace_);
    }
    if (want_stress)
    {
        if (!res.converged)
            throw std::runtime_error("GpwDft: stress requested at an unconverged density");
        sigma =
            internal::gpw_stress_at_state_impl(*geometry_, *this, res, workspace_, stress_strain_h(), stress_axes());
    }
    // The hosting phase owns zeroing, so every write is `+=`.
    internal::add_energy_to_frame(frame, res);
    if (ctx.exec.forces_requested)
        internal::add_forces_to_frame(frame, forces);
    if (want_stress)
        internal::add_stress_to_frame(frame, sigma);
    return res.iterations;
}

// ── internal::GpwDftAccess — the atom-level door ────────────────────────────

namespace internal
{

void require_converged(const GpwResult& result, int max_iter)
{
    if (!result.converged)
    {
        throw std::runtime_error("GPW: the SCF did not converge in " + std::to_string(max_iter) +
                                 " iterations, so its energy and gradient are not usable by a "
                                 "parent loop. Raise max_iter, loosen set_convergence, or "
                                 "change the mixing, level shift or smearing");
    }
}

void refuse_serial_replicas(const Context& context)
{
    if (context.exec.serial_on_replica && context.mpi_size > 1)
    {
        throw std::runtime_error("GPW: independent serial replicas under multi-rank MPI are "
                                 "unsupported; GPW collective execution uses MPI_COMM_WORLD");
    }
}

void add_energy_to_frame(Frame& frame, const GpwResult& result)
{
    const double energy_ev = result.energy_ha * units::kHartreeInEv;
    frame.meta.get(kEnergy) += energy_ev;
    frame.meta.get(kEnergyElectronic) += energy_ev;
}

void add_forces_to_frame(Frame& frame, const std::vector<std::array<double, 3>>& forces)
{
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    for (std::size_t i = 0; i < forces.size(); ++i)
    {
        fx[i] += forces[i][0] * units::kHartreePerBohrInEvPerAngstrom;
        fy[i] += forces[i][1] * units::kHartreePerBohrInEvPerAngstrom;
        fz[i] += forces[i][2] * units::kHartreePerBohrInEvPerAngstrom;
    }
}

void add_stress_to_frame(Frame& frame, const std::array<double, 6>& sigma)
{
    const double volume = frame.box.volume();
    auto& virial = frame.meta.get(kStress);
    for (std::size_t k = 0; k < 6; ++k)
        virial[k] += sigma[k] * units::kHartreePerBohr3InEvPerAngstrom3 * volume;
}

std::array<double, 3> cell_from_box(const Box& box)
{
    if (!box.is_orthorhombic())
    {
        const Mat3& h = box.cell();
        std::string msg = "GpwDft: GPW supports orthorhombic cells only, but "
                          "the frame cell is sheared (";
        bool first = true;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                if (i == j || h(i, j) == 0.0)
                    continue;
                if (!first)
                    msg += ", ";
                first = false;
                msg += "h(" + std::to_string(i) + "," + std::to_string(j) + ")=" + std::to_string(h(i, j));
            }
        }
        msg += " [Angstrom]). Supply a diagonal cell matrix (e.g. "
               "cpu::Box::orthorhombic(a, b, c)), or use a method that "
               "handles a general cell.";
        throw std::invalid_argument(msg);
    }
    return {box.length(0) * units::kAngstromInBohr, box.length(1) * units::kAngstromInBohr,
            box.length(2) * units::kAngstromInBohr};
}

void GpwDftAccess::invalidate_reference(GpwDft& m) { m.result_.converged = false; }

int GpwDftAccess::exchange_max_iter(GpwDft& m, int max_iter) noexcept { return std::exchange(m.max_iter_, max_iter); }

KSampling GpwDftAccess::exchange_k_points(GpwDft& m, KSampling sampling)
{
    return std::exchange(m.k_points_, std::move(sampling));
}

void GpwDftAccess::require_built(const GpwDft& m, const char* caller)
{
    if (m.treatment_ == GpwDft::DensityTreatment::GAPW)
        throw std::logic_error("Frozen GAPW provides no orbitals");
    if (!m.built_)
        throw std::logic_error(std::string(caller) + ": the method is used before build(frame)");
}

void GpwDftAccess::set_cell(GpwDft& m, const std::array<double, 3>& cell_bohr) { m.cell_ = cell_bohr; }

void GpwDftAccess::build(GpwDft& m, const std::vector<GpwAtom>& reference) { m.build_atoms_(reference); }

GpwResult& GpwDftAccess::run(GpwDft& m, const std::vector<GpwAtom>& atoms, const RealMatrix* guess_C,
                             const RealMatrix* guess_P, const RealMatrix* guess_P_beta,
                             const std::vector<linalg::CplxMatrix>* guess_P_k,
                             const std::vector<linalg::CplxMatrix>* guess_P_k_beta)
{
    return m.run_atoms_(nullptr, atoms, guess_C, guess_P, guess_P_beta, guess_P_k, guess_P_k_beta);
}

RealMatrix GpwDftAccess::overlap(const GpwDft& m, const std::vector<GpwAtom>& atoms) { return m.overlap_atoms_(atoms); }

std::vector<linalg::CplxMatrix> GpwDftAccess::overlap_k(const GpwDft& m, const std::vector<GpwAtom>& atoms)
{
    return m.overlap_k_atoms_(atoms);
}

GpwDft GpwDftAccess::clone(const GpwDft& m) { return {m, m.cell_}; }

GpwDft GpwDftAccess::with_parameters(const GpwParameters& parameters, const std::array<double, 3>& cell_bohr)
{
    return {parameters, cell_bohr};
}

std::vector<GpwAtom> GpwDftAccess::atoms_from_frame(const GpwParameters& m, const Frame& frame)
{
    const int n = frame.nlocal();
    if (n < 1)
    {
        throw std::invalid_argument("GpwDft: empty Frame (nothing to solve) — fill kAtom_x/y/z and "
                                    "kAtom_atomic_number (Z) first");
    }
    const int* __restrict sp_type = frame.span(kAtom_atomic_number);
    const StorageReal* __restrict sp_x = frame.span(kAtom_x);
    const StorageReal* __restrict sp_y = frame.span(kAtom_y);
    const StorageReal* __restrict sp_z = frame.span(kAtom_z);
    std::vector<GpwAtom> atoms;
    atoms.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const int z = sp_type[i];
        const Kind* kind = nullptr;
        for (const Kind& k : m.kinds())
        {
            if (static_cast<int>(k.element) == z)
            {
                kind = &k;
                break;
            }
        }
        if (kind == nullptr)
        {
            throw std::invalid_argument("GpwDft: atom " + std::to_string(i) + " has Z=" + std::to_string(z) +
                                        " but no Kind is configured for it — add "
                                        "Kind{element, GaussianBasis(element, \"<basis>\"), "
                                        "GthPotential(element, \"<pp>\")} to the kinds of the method");
        }
        const double pos[3] = {sp_x[i] * units::kAngstromInBohr, sp_y[i] * units::kAngstromInBohr,
                               sp_z[i] * units::kAngstromInBohr};
        atoms.emplace_back(pos, kind->basis, kind->pot, z);
    }
    return atoms;
}

const GpwGeometry& GpwDftAccess::geometry(const GpwDft& m)
{
    if (!m.geometry_)
        throw std::logic_error("GPW derivative requires an assembled geometry");
    return *m.geometry_;
}

const GpwWorkspace& GpwDftAccess::workspace(const GpwDft& m) { return m.workspace_; }

} // namespace internal

// ── GpwDft Driver node: multi-path DIIS / OT stages ─────────────────────────

void GpwDft::reset_built_driver_()
{
    const auto internal_stage = [&](const cpu::Component* component) {
        return component == ks_build_stage_.get() || component == mix_stage_.get() || component == diag_stage_.get() ||
               component == density_stage_.get() || component == converged_stage_.get();
    };
    this->mutation_lock_ = nullptr;
    this->backend_ = nullptr;
    if (host_runtime_)
        this->mutation_lock_ = &host_runtime_->dispatch_active();
    this->built_plugins_.clear();
    std::erase_if(this->pending_, [&](const auto& binding) { return internal_stage(binding.component); });
    std::erase_if(this->criteria_, internal_stage);
    ks_build_stage_ = nullptr;
    mix_stage_ = nullptr;
    diag_stage_ = nullptr;
    density_stage_ = nullptr;
    converged_stage_ = nullptr;
    this->plan_ = {};
    driver_built_ = false;
    wired_self_ = nullptr;
}

void GpwDft::ensure_path_stages_(KsBuildStage::Op ks, MixStage::Op mix, DiagonalizeStage::Op diag,
                                 DensityStage::Op dens, bool respect_nostop)
{
    if (driver_built_)
    {
        if (wired_self_ == this)
            return;
        reset_built_driver_();
    }

    // Only private registration happens here. The callbacks of the stages run
    // with the lock of the parent.
    const ScopedValue<const bool*> unlocked(this->mutation_lock_, nullptr);

    ks_build_stage_ = std::make_unique<KsBuildStage>([this, ks = std::move(ks)] {
        ks();
        this->metrics_.energy = loop_e_total_ * units::kHartreeInEv;
        this->metrics_.residual = loop_err_norm_;
        // The rule that ends the loop also keeps the density that built
        // this Hamiltonian: the later stages leave it unchanged.
        loop_skip_update_ = converged_stage_->accepts();
    });
    mix_stage_ = std::make_unique<MixStage>(std::move(mix), loop_skip_update_);
    diag_stage_ = std::make_unique<DiagonalizeStage>(std::move(diag), loop_skip_update_);
    density_stage_ = std::make_unique<DensityStage>(std::move(dens), loop_skip_update_);
    converged_stage_ = std::make_unique<GpwConverged>(loop_prev_energy_, loop_e_total_, loop_err_norm_, loop_tol_,
                                                      loop_residual_tol_, respect_nostop);

    this->on(ATV::gpw::Phase::ks_build).add_ref(*ks_build_stage_);
    this->on(ATV::gpw::Phase::mix).add_ref(*mix_stage_);
    this->on(ATV::gpw::Phase::diagonalize).add_ref(*diag_stage_);
    this->on(ATV::gpw::Phase::density).add_ref(*density_stage_);
    this->add_criterion_ref(*converged_stage_);

    if (!nested_active_)
        this->set_serial_on_replica();
    cpu::Driver<ATV::gpw::Phase>::build();
    driver_built_ = true;
    wired_self_ = this;
}

int GpwDft::step_limit_() const { return nested_budget_ < 0 ? max_iter() : std::min(max_iter(), nested_budget_); }

namespace
{

/// The stage plan of a nested solve on the Runtime of its parent.
class HostedPlan
{
  public:
    HostedPlan(cpu::Runtime& host, const Plan<cpu::Component>& plan, IterationStatus& status,
               ConvergenceMetrics& metrics)
        : host_(&host), plan_(plan)
    {
        host.build_plan(plan);
        saved_ = std::exchange(host.context().loop, {&status, &metrics});
    }
    ~HostedPlan()
    {
        try
        {
            close();
        }
        catch (...) // NOLINT(bugprone-empty-catch): the error that ended the solve is the one to report
        {
        }
    }
    HostedPlan(const HostedPlan&) = delete;
    HostedPlan& operator=(const HostedPlan&) = delete;

    /// Release the plan. An error of the release reaches the caller only here.
    void close()
    {
        if (host_ == nullptr)
            return;
        host_->context().loop = saved_;
        std::exchange(host_, nullptr)->destroy_plan(plan_);
    }

  private:
    cpu::Runtime* host_;
    const Plan<cpu::Component>& plan_;
    LoopServices saved_;
};

/// Ends an own Runtime after an error, while its Frame is still alive.
class OwnedRun
{
  public:
    explicit OwnedRun(cpu::Runtime* runtime) : runtime_(runtime) {}
    ~OwnedRun()
    {
        if (runtime_ != nullptr)
            runtime_->unwind_failed_run();
    }
    OwnedRun(const OwnedRun&) = delete;
    OwnedRun& operator=(const OwnedRun&) = delete;
    void completed() { runtime_ = nullptr; }

  private:
    cpu::Runtime* runtime_;
};

} // namespace

void GpwDft::iterate_(cpu::Runtime& runtime, const std::function<void(int)>& step, ATV::electronic::EnergyResult& res)
{
    const int limit = step_limit_();
    const bool trace = ATV::detail::environment("ATV_GPW_TRACE") != nullptr;
    for (int iter = 0; iter < limit; ++iter)
    {
        mutable_outer_status().reset();
        loop_iteration_ = iter;
        loop_prev_energy_ = iter > 0 ? loop_e_total_ : std::numeric_limits<double>::quiet_NaN();
        res.iterations = iter + 1;
        step(iter);
        res.iterations = iter + 1;
        if (!loop_ot_path_)
            res.energy_ha = loop_e_total_;
        this->metrics_.energy = loop_e_total_ * units::kHartreeInEv;
        this->metrics_.residual = loop_err_norm_;
        if (trace)
        {
            ATV_INFO_CAT("gpw", "iteration {:>2}: E={:.8f} residual={:.2e} skip={}", iter, loop_e_total_,
                         loop_err_norm_, static_cast<int>(loop_skip_update_));
        }
        if (poll_criteria_(iter, runtime.frame(), runtime.context()) != ATV::Verdict::Continue)
            return;
    }
}

bool GpwDft::drive_stage_loop_(ATV::electronic::EnergyResult& res)
{
    {
        const ScopedValue<const bool*> unlocked(this->mutation_lock_, nullptr);
        cpu::Driver<ATV::gpw::Phase>::build();
    }
    if (nested_active_ && host_runtime_ != nullptr)
    {
        cpu::Runtime& host = *host_runtime_;
        HostedPlan hosted(host, this->plan(), this->mutable_outer_status(), this->metrics_);
        this->metrics_ = ConvergenceMetrics{};
        iterate_(host, [&](int iter) { host.step_plan(this->plan(), iter); }, res);
        hosted.close();
    }
    else
    {
        cpu::Frame loop_frame;
        setup_pass(loop_frame);
        OwnedRun owned(this->backend_.get());
        iterate_(*this->backend_, [&](int iter) { step_once(iter); }, res);
        teardown_pass();
        owned.completed();
    }
    res.converged = this->converged();
    if (!loop_ot_path_)
        res.energy_ha = loop_e_total_;
    return res.converged;
}

bool GpwDft::drive_path_diis_(const PathOpFactory& factory, ATV::electronic::EnergyResult& res, bool respect_nostop)
{
    reset_built_driver_();
    loop_ot_path_ = false;
    loop_tol_ = tol();
    loop_residual_tol_ = residual_tol();
    loop_e_total_ = 0;
    loop_err_norm_ = 0;
    loop_skip_update_ = false;
    auto [ks, mix, diag, dens] = factory(loop_e_total_, loop_err_norm_, loop_prev_energy_);
    ensure_path_stages_(std::move(ks), std::move(mix), std::move(diag), std::move(dens), respect_nostop);
    return run_stages_(res);
}

bool GpwDft::drive_path_ot_(OtMeasure measure, OtUpdate update, GpwResult& res)
{
    reset_built_driver_();
    loop_ot_path_ = true;
    loop_tol_ = tol();
    loop_e_total_ = 0;
    loop_err_norm_ = 0;
    loop_skip_update_ = false;
    ensure_path_stages_(
        [&, measure = std::move(measure)] {
            std::tie(loop_err_norm_, loop_residual_tol_) = measure(loop_iteration_);
            loop_e_total_ = res.energy_ha;
        },
        [] {}, [] {},
        [&, update = std::move(update)] {
            if (update(loop_iteration_))
            {
                this->mutable_outer_status().stop_requested = true;
                this->mutable_outer_status().reason = "the orbital transformation reached its step limit";
            }
        },
        false);
    return run_stages_(res);
}

bool GpwDft::run_stages_(ATV::electronic::EnergyResult& res)
{
    try
    {
        const bool converged = drive_stage_loop_(res);
        reset_built_driver_();
        return converged;
    }
    catch (...)
    {
        reset_built_driver_();
        throw;
    }
}

} // namespace ATV::cpu::gpw
