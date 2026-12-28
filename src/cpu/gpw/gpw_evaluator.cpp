/// @file src/cpu/gpw/gpw_evaluator.cpp
/// @brief Implementation of the GPW energy evaluator component (see header).

#include "atomiverse/cpu/gpw/gpw_evaluator.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/gpw/internal/gpw_stress.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/occupied_links.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::gpw
{

namespace
{
using internal::GpwAtom;
using internal::GpwDftAccess;

/// Caps the SCF iterations of a method while it lives. Zero evaluates the
/// Hamiltonian at the supplied density.
class IterationCap
{
  public:
    IterationCap(GpwDft& method, int max_iter)
        : method_(method), saved_(GpwDftAccess::exchange_max_iter(method, max_iter))
    {
    }
    ~IterationCap() { GpwDftAccess::exchange_max_iter(method_, saved_); }
    IterationCap(const IterationCap&) = delete;
    IterationCap& operator=(const IterationCap&) = delete;
    IterationCap(IterationCap&&) = delete;
    IterationCap& operator=(IterationCap&&) = delete;

  private:
    GpwDft& method_;
    int saved_;
};

/// Orbital propagator with the mass and thermostat of @p mode.
template <class Propagator, class Mode>
Propagator make_propagator(const Mode& mode)
{
    Propagator propagator(mode.mu_au);
    propagator.thermostat = mode.thermostat;
    propagator.ekin_target_ha = mode.ekin_target_ha;
    propagator.tau_e_fs = mode.tau_e_fs;
    return propagator;
}

/// Publish the two CPMD electronic energies [eV] on the frame, so Observers,
/// Thermo and `cpu::md::CpmdConserved` see the adiabaticity signal that used
/// to be reachable only through `last_electronic_ke_ev()`. Called from every
/// CPMD branch (Γ and multi-k, RKS and collinear UKS) plus the cold seed,
/// which publishes zeros — the electronic degrees of freedom have not moved
/// yet.
/// The keys are open-schema (not pre-inserted by `Frame(int)`), so the first
/// launch inserts and later launches overwrite (the `kDipole` pattern).
/// @param frame Frame to write.
/// @param te_ev Fictitious electronic kinetic energy \(T_e\) [eV].
/// @param etherm_ev Electronic Nosé–Hoover thermostat energy [eV].
void publish_electronic_energies(cpu::Frame& frame, double te_ev, double etherm_ev)
{
    if (!frame.meta.contains(kEnergyElectronKinetic.key))
    {
        frame.meta.insert(kEnergyElectronKinetic, te_ev);
    }
    else
    {
        frame.meta.set(kEnergyElectronKinetic, te_ev);
    }
    if (!frame.meta.contains(kEnergyElectronThermostat.key))
    {
        frame.meta.insert(kEnergyElectronThermostat, etherm_ev);
    }
    else
    {
        frame.meta.set(kEnergyElectronThermostat, etherm_ev);
    }
}

/// Complex Bloch density from occupied coefficients:
/// \(P = f\,C_{\mathrm{occ}} C_{\mathrm{occ}}^\dagger\) (occupancy f per
/// orbital: 2 for closed-shell RKS, 1 per spin channel). Shared by the
/// multi-k CPMD fixed-density step and the multi-k linearized-XL warm step.
/// @param C Bloch coefficients (nb × m, columns = orbitals). @param n_occ
/// Occupied column count (≤ m). @param occ Occupancy f (dimensionless).
/// @return Hermitian nb × nb density (dimensionless).
linalg::CplxMatrix density_from_cocc(const linalg::CplxMatrix& C, int n_occ, double occ)
{
    using Cplx = std::complex<double>;
    const int nb = static_cast<int>(C.shape(0));
    linalg::CplxMatrix P = xt::zeros<Cplx>({static_cast<std::size_t>(nb), static_cast<std::size_t>(nb)});
    for (int o = 0; o < n_occ; ++o)
    {
        for (int mu = 0; mu < nb; ++mu)
        {
            const Cplx cmu = occ * C(mu, o);
            for (int nu = 0; nu < nb; ++nu)
                P(mu, nu) += cmu * std::conj(C(nu, o));
        }
    }
    return P;
}

/// Row-major flat occupied block (the `GpwResult::C_occ_k` layout the k-path
/// force/stress assembly consumes).
/// @param C Bloch coefficients (nb × m). @param n_occ Occupied columns.
/// @return Flat nb × n_occ complex block, row-major.
std::vector<std::complex<double>> flatten_occ(const linalg::CplxMatrix& C, int n_occ)
{
    const int nb = static_cast<int>(C.shape(0));
    std::vector<std::complex<double>> flat(static_cast<std::size_t>(nb) * static_cast<std::size_t>(n_occ));
    for (int mu = 0; mu < nb; ++mu)
    {
        for (int o = 0; o < n_occ; ++o)
        {
            flat[static_cast<std::size_t>(mu) * static_cast<std::size_t>(n_occ) + static_cast<std::size_t>(o)] =
                C(mu, o);
        }
    }
    return flat;
}

/// Expectation values ε_i = Re (C† H C)_ii of the first columns, which are
/// the eigenvalues on the Born–Oppenheimer surface.
/// @param C Bloch coefficients (nb × m). @param H KS matrix [Hartree].
/// @param n_occ Occupied columns.
/// @return ε_i [Hartree].
std::vector<double> orbital_energies(const linalg::CplxMatrix& C, const linalg::CplxMatrix& H, int n_occ)
{
    using Cplx = std::complex<double>;
    const int nb = static_cast<int>(C.shape(0));
    std::vector<double> eps(static_cast<std::size_t>(n_occ), 0.0);
    for (int o = 0; o < n_occ; ++o)
    {
        Cplx s(0, 0);
        for (int mu = 0; mu < nb; ++mu)
        {
            Cplx hco(0, 0);
            for (int nu = 0; nu < nb; ++nu)
                hco += H(mu, nu) * C(nu, o);
            s += std::conj(C(mu, o)) * hco;
        }
        eps[static_cast<std::size_t>(o)] = s.real();
    }
    return eps;
}

/// Copy of the first @p n_occ columns of the Γ orbitals.
linalg::RealMatrix occupied_block(const linalg::RealMatrix& C, int n_occ)
{
    return xt::view(C, xt::all(), xt::range(0, n_occ));
}

/// Re Tr[H M] of two matrices in the AO basis [Hartree].
template <class Matrix>
double trace_product(const Matrix& H, const Matrix& M)
{
    const int n = static_cast<int>(H.shape(0));
    double t = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            t += std::real(H(i, j) * M(j, i));
    }
    return t;
}

/// Löwdin ⟨S²⟩ = s_z(s_z+1) + N_β − Σ|C_αᵀ S C_β|² of the first
/// @p n_alpha and @p n_beta columns.
double spin_squared(const linalg::RealMatrix& C_alpha, int n_alpha, const linalg::RealMatrix& C_beta, int n_beta,
                    const linalg::RealMatrix& S)
{
    const double sz = 0.5 * static_cast<double>(n_alpha - n_beta);
    double overlap = 0.0;
    if (n_alpha > 0 && n_beta > 0)
    {
        const int nb = static_cast<int>(S.shape(0));
        linalg::RealMatrix SC = xt::zeros<double>({static_cast<std::size_t>(nb), static_cast<std::size_t>(n_beta)});
        for (int mu = 0; mu < nb; ++mu)
        {
            for (int nu = 0; nu < nb; ++nu)
            {
                for (int j = 0; j < n_beta; ++j)
                    SC(mu, j) += S(mu, nu) * C_beta(nu, j);
            }
        }
        for (int i = 0; i < n_alpha; ++i)
        {
            for (int j = 0; j < n_beta; ++j)
            {
                double s = 0.0;
                for (int mu = 0; mu < nb; ++mu)
                    s += C_alpha(mu, i) * SC(mu, j);
                overlap += s * s;
            }
        }
    }
    return sz * (sz + 1.0) + static_cast<double>(n_beta) - overlap;
}

/// Whether every k point has a seeded propagator.
template <class Propagator>
bool all_ready(const std::vector<Propagator>& propagators)
{
    return !propagators.empty() &&
           std::ranges::all_of(propagators, [](const Propagator& propagator) { return propagator.ready(); });
}

/// Predict the density of every k point.
/// @return False while a history is too short.
bool predict_all(const std::vector<electronic::ASPCPredictorCplx>& histories, std::vector<linalg::CplxMatrix>& P_k)
{
    P_k.resize(histories.size());
    for (std::size_t k = 0; k < histories.size(); ++k)
    {
        if (!histories[k].predict(P_k[k]))
            return false;
    }
    return !histories.empty();
}

/// Copy the auxiliary XL-BOMD density of every k point.
void auxiliary_densities(const std::vector<electronic::XlBomdCplx>& propagators, std::vector<linalg::CplxMatrix>& P_k)
{
    P_k.resize(propagators.size());
    for (std::size_t k = 0; k < propagators.size(); ++k)
        P_k[k] = propagators[k].aux();
}

/// Move the auxiliary density toward @p P, or start again without one.
void advance_or_reset(electronic::XlBomd& propagator, const linalg::RealMatrix& P, bool converged)
{
    if (converged && P.size() > 0)
    {
        propagator.advance(P);
    }
    else
    {
        propagator.reset();
    }
}

/// The k-point collectives of a method run on every rank of the job.
void refuse_serial_replicas(const cpu::Context& context)
{
    if (context.exec.serial_on_replica && context.mpi_size > 1)
    {
        throw std::runtime_error("GPWEvaluator: independent serial replicas "
                                 "under multi-rank MPI are "
                                 "unsupported; GPW collective execution "
                                 "currently uses MPI_COMM_WORLD");
    }
}

/// Add forces [Hartree/Bohr] to the frame's `kAtom_f*` [eV/Å].
void add_forces_to_frame(cpu::Frame& frame, const std::vector<std::array<double, 3>>& forces)
{
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    for (std::size_t i = 0; i < forces.size(); ++i)
    {
        fx[i] += forces[i][0] * ATV::units::kHartreePerBohrInEvPerAngstrom;
        fy[i] += forces[i][1] * ATV::units::kHartreePerBohrInEvPerAngstrom;
        fz[i] += forces[i][2] * ATV::units::kHartreePerBohrInEvPerAngstrom;
    }
}

/// Accumulate a Voigt stress [Hartree/Bohr³] onto the frame's `kStress`
/// [eV/Å³]. Shared by the converged-SCF stress block and the linearized-XL
/// shadow-density stress on both warm branches (Γ and multi-k).
/// @param frame Frame to write. @param sigma_ha Voigt σ [Hartree/Bohr³].
void add_stress_to_frame(cpu::Frame& frame, const std::array<double, 6>& sigma_ha)
{
    // 1 Ha/Bohr³ = kHartreeInEv / (kBohrInAngstrom)³ eV/Å³
    const double ha_bohr3_to_ev_a3 =
        ATV::units::kHartreeInEv /
        (ATV::units::kBohrInAngstrom * ATV::units::kBohrInAngstrom * ATV::units::kBohrInAngstrom);
    // kStress is the EXTENSIVE Voigt virial [eV] (see core/frame_schema.h): it
    // is `+=`-accumulated by every evaluator and MPI-summed over ranks, and
    // both of those are only defined for an extensive quantity. GPW computes
    // the intensive σ = −(1/Ω)∂E/∂ε, so the volume goes back in here — the
    // method-level Ha/Bohr³ return stays intensive.
    const double vol = frame.box.volume();
    auto& st = frame.meta.get(kStress);
    for (int k = 0; k < 6; ++k)
        st[static_cast<std::size_t>(k)] += sigma_ha[static_cast<std::size_t>(k)] * ha_bohr3_to_ev_a3 * vol;
}
} // namespace

void GPWEvaluator::set_timestep(double dt_fs)
{
    if (!(dt_fs > 0.0) || !std::isfinite(dt_fs))
    {
        throw std::invalid_argument("GPWEvaluator::set_timestep: nuclear timestep must be finite and "
                                    "> 0 (fs), got " +
                                    std::to_string(dt_fs));
    }
    cpmd_dt_fs_ = dt_fs;
}

void GPWEvaluator::set_compute_stress(bool on, bool finite_difference)
{
    check_stress_(mode_, on, finite_difference);
    compute_stress_ = on;
    stress_use_fd_ = finite_difference;
}

void GPWEvaluator::check_stress_(const Mode& mode, bool on, bool finite_difference)
{
    if (!on)
        return;
    if (std::holds_alternative<CarParrinelloMode>(mode))
        throw std::invalid_argument("GPWEvaluator: Car-Parrinello dynamics has no stress");
    const auto* xl = std::get_if<XlBomdMode>(&mode);
    if (finite_difference && xl != nullptr && xl->linearized)
    {
        throw std::invalid_argument("GPWEvaluator: finite differences of converged strained cells give the "
                                    "Born-Oppenheimer stress, not that of linearized XL-BOMD");
    }
}

void GPWEvaluator::set_mode_(Mode mode)
{
    if (!std::holds_alternative<std::monostate>(mode_))
        throw std::invalid_argument("GPWEvaluator: this evaluator already drives another electronic dynamics");
    const auto* xl = std::get_if<XlBomdMode>(&mode);
    if (xl != nullptr)
        (void)electronic::XlBomd(xl->order); // refuses an order without coefficients
    check_stress_(mode, compute_stress_, stress_use_fd_);
    compute_forces_ = compute_forces_ || xl == nullptr || xl->linearized;
    mode_ = mode;
}

void GPWEvaluator::build(const cpu::BuildContext& ctx)
{
    if (std::holds_alternative<ATV::pw::D2>(method_.dispersion()))
        throw std::invalid_argument("GPWEvaluator does not support D2. Use GpwDft directly.");
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        auto native = units::convert(ctx.frame, "electronic");
        build({ctx.runtime, native});
        return;
    }

    refuse_serial_replicas(ctx.runtime);
    // The method maps the Frame to its atoms and checks its parameters.
    method_.build(ctx.frame);

    xl_.reset();
    xl_beta_.reset();
    xl_k_.clear();
    xl_k_beta_.clear();
    cpmd_.reset();
    cpmd_beta_.reset();
    cpmd_k_.clear();
    cpmd_k_beta_.clear();
    sgcp_aspc_.reset();
    sgcp_aspc_beta_.reset();
    sgcp_aspc_k_.clear();
    sgcp_aspc_k_beta_.clear();
    last_te_ev_ = 0.0;
    last_etherm_ev_ = 0.0;
    if (method_.use_ot() && (is_xl_bomd() || is_cpmd()))
    {
        throw std::invalid_argument("GPWEvaluator: XL-BOMD and Car-Parrinello dynamics need the diagonalization SCF, "
                                    "not the orbital transformation");
    }
    if (is_cpmd())
    {
        // The orbitals move with the clock of the nuclei, which the MD
        // integrator pushes through `set_timestep`.
        if (!(cpmd_dt_fs_ > 0.0))
        {
            throw std::runtime_error("GPWEvaluator: Car-Parrinello dynamics needs an MD integrator publishing the "
                                     "timestep (TimestepProvider)");
        }
        if (method_.is_uks() && method_.n_alpha() < 1)
            throw std::invalid_argument("GPWEvaluator: Car-Parrinello UKS requires n_alpha >= 1");
    }
    // The first SCF tells the number of k points; their propagators wait for it.
    if (method_.uses_kpath())
        return;
    if (const auto* xl = std::get_if<XlBomdMode>(&mode_))
    {
        xl_.emplace(xl->order);
        if (method_.is_uks())
            xl_beta_.emplace(xl->order);
    }
    else if (const auto* second_gen = std::get_if<SecondGenMode>(&mode_))
    {
        sgcp_aspc_.emplace(second_gen->order);
        if (method_.is_uks())
            sgcp_aspc_beta_.emplace(second_gen->order);
    }
}

/// What one launch computes, and where.
struct GPWEvaluator::Step
{
    cpu::Frame& frame;                 ///< Frame in electronic units.
    const std::vector<GpwAtom>& atoms; ///< Geometry [Bohr].
    bool want_forces;                  ///< Add forces to the frame.
    bool want_stress;                  ///< Add the cell stress to the frame.
    /// Evaluate the present electronic state without moving it: a force
    /// initialization or a trial energy.
    bool initializing;
};

void GPWEvaluator::launch(const cpu::LaunchContext& ctx)
{
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step, ctx.forces_requested, ctx.stress_requested});
        });
        return;
    }
    refuse_serial_replicas(ctx.runtime);

    const auto* const xl_mode = std::get_if<XlBomdMode>(&mode_);
    const auto* const cp_mode = std::get_if<CarParrinelloMode>(&mode_);
    const auto* const second_gen = std::get_if<SecondGenMode>(&mode_);
    const bool linearized = xl_mode != nullptr && xl_mode->linearized;
    const bool trial = ctx.runtime.exec.trial_evaluation;
    if (trial && (cp_mode != nullptr || second_gen != nullptr || linearized))
    {
        throw std::runtime_error("GPWEvaluator: propagating/shadow electronic "
                                 "modes cannot score reversible trials");
    }

    // Re-read every launch, not only at build: this is the variable-cell
    // path, and TriclinicCellRelax and ParrinelloRahmanNPT both write a general
    // cell matrix back to the Frame between launches. `cell_from_box` refuses
    // a sheared cell rather than silently reducing it to its diagonal; the
    // method rebuilds every geometry-dependent structure (grids, lattice
    // images, S/T/Vpp) per call, so a box change between launches is
    // well-defined.
    GpwDftAccess::set_cell(method_, internal::cell_from_box(ctx.frame.box));
    const auto atoms = GpwDftAccess::atoms_from_frame(method_, ctx.frame);
    const Step step{ctx.frame, atoms, compute_forces_ && ctx.forces_requested, compute_stress_ && ctx.stress_requested,
                    ctx.runtime.exec.initializing_forces || trial};

    if (car_parrinello_ready_k_())
    {
        car_parrinello_k_(step);
    }
    else if (car_parrinello_ready_())
    {
        car_parrinello_(step);
    }
    else if (second_gen != nullptr && !step.initializing && method_.uses_kpath())
    {
        second_gen_k_(step, *second_gen);
    }
    else if (second_gen != nullptr && !step.initializing)
    {
        second_gen_(step, *second_gen);
    }
    else if (linearized && xl_ && xl_->ready() && (!method_.is_uks() || (xl_beta_ && xl_beta_->ready())))
    {
        shadow_(step);
    }
    else if (linearized && all_ready(xl_k_) &&
             (!method_.is_uks() || (xl_k_beta_.size() == xl_k_.size() && all_ready(xl_k_beta_))))
    {
        shadow_k_(step);
    }
    else
    {
        solve_(step);
    }
}

void GPWEvaluator::add_energy_(cpu::Frame& frame) const
{
    frame.meta.get(kEnergy) += last_.e_total * ATV::units::kHartreeInEv;
    frame.meta.get(kEnergyElectronic) += last_.e_total * ATV::units::kHartreeInEv;
}

std::vector<std::array<double, 3>> GPWEvaluator::forces_from_scf_(const GpwResult& scf) const
{
    return internal::gpw_forces_from_scf(GpwDftAccess::geometry(method_), method_, scf,
                                         GpwDftAccess::workspace(method_));
}

std::vector<std::array<double, 3>> GPWEvaluator::forces_at_corrector_() const
{
    GpwResult corrected = last_;
    corrected.converged = true;
    return forces_from_scf_(corrected);
}

void GPWEvaluator::add_stress_at_state_(cpu::Frame& frame)
{
    last_stress_ha_ = internal::gpw_stress_at_state_impl(GpwDftAccess::geometry(method_), method_, last_,
                                                         GpwDftAccess::workspace(method_), method_.stress_strain_h(),
                                                         method_.stress_axes());
    add_stress_to_frame(frame, last_stress_ha_);
}

void GPWEvaluator::publish_electronic_(cpu::Frame& frame, double kinetic_ha, double thermostat_ha)
{
    last_te_ev_ = kinetic_ha * ATV::units::kHartreeInEv;
    last_etherm_ev_ = thermostat_ha * ATV::units::kHartreeInEv;
    publish_electronic_energies(frame, last_te_ev_, last_etherm_ev_);
}

// ── Car–Parrinello ───────────────────────────────────────────────────────
// Seed: one full SCF + BO analytic forces, then hand occupied C to Cpmd.
// Later steps: fixed-density KS eval (max_iter=0) + forces at that
// density + electronic Verlet. Nuclear PE is E_KS only; T_e is published
// on frame.meta[kEnergyElectronKinetic] (and last_electronic_ke_ev())
// for cpu::md::CpmdConserved to assemble the CP conserved energy.
// RKS Γ: one real propagator (occ=2). UKS Γ: dual α/β (occ=1 each).
// Multi-k RKS: one CpmdCplx per sampled k (occ=2). Multi-k UKS: one
// CpmdCplx per (k, spin), occ=1 each (β set empty when n_beta == 0).
//
// Warm force preparation evaluates the current electronic state on copies of
// the propagators, without advancing the persistent orbitals and velocities.

bool GPWEvaluator::car_parrinello_ready_k_() const
{
    if (!all_ready(cpmd_k_))
        return false;
    return method_.n_beta() == 0 || (cpmd_k_beta_.size() == cpmd_k_.size() && all_ready(cpmd_k_beta_));
}

bool GPWEvaluator::car_parrinello_ready_() const
{
    if (!cpmd_ || !cpmd_->ready())
        return false;
    return method_.n_beta() < 1 || (cpmd_beta_ && cpmd_beta_->ready());
}

void GPWEvaluator::car_parrinello_(const Step& step)
{
    if (!cpmd_)
        throw std::logic_error("GPWEvaluator: a Car-Parrinello step needs seeded orbitals");
    std::optional<electronic::Cpmd> alpha_copy;
    std::optional<electronic::Cpmd> beta_copy;
    if (step.initializing)
        beta_copy = cpmd_beta_;
    electronic::Cpmd& alpha = step.initializing ? alpha_copy.emplace(*cpmd_) : *cpmd_;
    std::optional<electronic::Cpmd>& beta = step.initializing ? beta_copy : cpmd_beta_;
    const bool uks = method_.is_uks();
    const double occupation = uks ? 1.0 : 2.0;

    // S is geometry-only: build it standalone, align, then evaluate the
    // fixed-density KS matrix ONCE at the aligned coefficients.
    // `GpwDft::overlap` runs the same Γ assembly the solve does.
    const linalg::RealMatrix S = GpwDftAccess::overlap(method_, step.atoms);
    const int nb = static_cast<int>(S.shape(0));
    alpha.align_to_overlap(S);
    if (beta)
        beta->align_to_overlap(S);
    // Empty beta C when n_beta == 0 (half-metal edge).
    const linalg::RealMatrix no_orbitals;
    const linalg::RealMatrix& C_beta = beta ? beta->C() : no_orbitals;
    {
        const linalg::RealMatrix P =
            linalg::build_density_matrix(alpha.C(), static_cast<int>(alpha.C().shape(1)), nb, occupation);
        linalg::RealMatrix P_beta;
        if (uks)
        {
            P_beta = beta ? linalg::build_density_matrix(C_beta, static_cast<int>(C_beta.shape(1)), nb, 1.0)
                          : linalg::RealMatrix(xt::zeros<double>(S.shape()));
        }
        const IterationCap fixed_density(method_, 0);
        last_ = GpwDftAccess::run(method_, step.atoms, /*guess_C=*/nullptr, &P, uks ? &P_beta : nullptr);
    }
    add_energy_(step.frame);

    if (step.want_forces)
    {
        const auto& geometry = GpwDftAccess::geometry(method_);
        const auto* const workspace = &GpwDftAccess::workspace(method_);
        if (uks && (last_.H_ks.size() == 0 || last_.H_ks_beta.size() == 0))
        {
            throw std::runtime_error("GPWEvaluator: UKS CPMD force path needs H_ks and "
                                     "H_ks_beta from fixed-density eval");
        }
        add_forces_to_frame(step.frame, uks ? internal::gpw_forces_at_density(geometry, method_, last_.P, alpha.C(),
                                                                              last_.H_ks, last_.P_beta, C_beta,
                                                                              last_.H_ks_beta, &last_, workspace)
                                            : internal::gpw_forces_at_density(geometry, method_, last_.P, alpha.C(),
                                                                              last_.H_ks, &last_, workspace));
    }

    if (!step.initializing)
    {
        alpha.advance(last_.H_ks, S, cpmd_dt_fs_, occupation);
        if (beta)
            beta->advance(last_.H_ks_beta, S, cpmd_dt_fs_, /*occ=*/1.0);
    }
    double kinetic = alpha.kinetic_ha();
    double thermostat = alpha.thermostat_energy_ha();
    if (beta)
    {
        kinetic += beta->kinetic_ha();
        thermostat += beta->thermostat_energy_ha();
    }
    publish_electronic_(step.frame, kinetic, thermostat);
}

void GPWEvaluator::car_parrinello_k_(const Step& step)
{
    std::vector<electronic::CpmdCplx> alpha_copy;
    std::vector<electronic::CpmdCplx> beta_copy;
    if (step.initializing)
    {
        alpha_copy = cpmd_k_;
        beta_copy = cpmd_k_beta_;
    }
    auto& alpha = step.initializing ? alpha_copy : cpmd_k_;
    auto& beta = step.initializing ? beta_copy : cpmd_k_beta_;
    const std::size_t nk = alpha.size();
    const bool uks = method_.is_uks();
    const double occupation = uks ? 1.0 : 2.0;
    const int n_occ = uks ? method_.n_alpha() : method_.n_occ();
    const bool have_beta = uks && !beta.empty();

    // S_k is geometry-only: build it standalone, align the propagated
    // coefficients against it, then evaluate the KS matrices ONCE at the
    // aligned density. `GpwDft::overlap_k` runs the same phased assembly
    // the solve does, so these are the very S_k the eval would report.
    const std::vector<linalg::CplxMatrix> S_k = GpwDftAccess::overlap_k(method_, step.atoms);
    if (S_k.size() != nk)
        throw std::runtime_error("GPWEvaluator: multi-k CPMD standalone overlap_k size != nk");
    cpmd_guess_p_k_.resize(nk);
    if (uks)
        cpmd_guess_p_k_beta_.resize(nk);
    for (std::size_t k = 0; k < nk; ++k)
    {
        alpha[k].align_to_overlap(S_k[k]);
        cpmd_guess_p_k_[k] = density_from_cocc(alpha[k].C(), n_occ, occupation);
        if (have_beta)
        {
            beta[k].align_to_overlap(S_k[k]);
            cpmd_guess_p_k_beta_[k] = density_from_cocc(beta[k].C(), method_.n_beta(), /*occ=*/1.0);
        }
        else if (uks)
        {
            // Half-metal edge (n_beta == 0): zero β density.
            cpmd_guess_p_k_beta_[k] = xt::zeros<std::complex<double>>(S_k[k].shape());
        }
    }
    {
        const IterationCap fixed_density(method_, 0);
        last_ = GpwDftAccess::run(method_, step.atoms, /*guess_C=*/nullptr, /*guess_P=*/nullptr,
                                  /*guess_P_beta=*/nullptr, &cpmd_guess_p_k_, uks ? &cpmd_guess_p_k_beta_ : nullptr);
    }
    if (last_.H_ks_k.size() != nk)
        throw std::runtime_error("GPWEvaluator: multi-k CPMD fixed-density missing H_ks_k");
    if (uks && last_.H_ks_k_beta.size() != nk)
        throw std::runtime_error("GPWEvaluator: multi-k UKS CPMD fixed-density missing H_ks_k_beta");
    add_energy_(step.frame);

    if (step.want_forces)
    {
        // The k-summed force assembly reads C_occ_k and ε_k = diag(C† H C).
        last_.C_occ_k.resize(nk);
        last_.eps_k.resize(nk);
        if (uks)
        {
            last_.C_occ_k_beta.assign(nk, {});
            last_.eps_k_beta.assign(nk, {});
        }
        for (std::size_t k = 0; k < nk; ++k)
        {
            last_.C_occ_k[k] = flatten_occ(alpha[k].C(), n_occ);
            last_.eps_k[k] = orbital_energies(alpha[k].C(), last_.H_ks_k[k], n_occ);
            if (have_beta)
            {
                last_.C_occ_k_beta[k] = flatten_occ(beta[k].C(), method_.n_beta());
                last_.eps_k_beta[k] = orbital_energies(beta[k].C(), last_.H_ks_k_beta[k], method_.n_beta());
            }
        }
        last_.converged = true;
        add_forces_to_frame(step.frame, forces_from_scf_(last_));
    }

    // Electronic steps: T_e = Σ_k w_k Σ_σ T_e^{(k,σ)}. With the
    // electronic Nose-Hoover engaged, each (k, σ) channel carries its
    // own NH variable and E_therm = Σ_k w_k Σ_σ E_therm^{(k,σ)} — the
    // same w_k the Lagrangian gives the fictitious KE and the band
    // energy, so the extended conserved energy stays consistent.
    double kinetic = 0.0;
    double thermostat = 0.0;
    for (std::size_t k = 0; k < nk; ++k)
    {
        if (!step.initializing)
        {
            alpha[k].advance(last_.H_ks_k[k], S_k[k], cpmd_dt_fs_, occupation);
            if (have_beta)
                beta[k].advance(last_.H_ks_k_beta[k], S_k[k], cpmd_dt_fs_, /*occ=*/1.0);
        }
        double kinetic_k = alpha[k].kinetic_ha();
        double thermostat_k = alpha[k].thermostat_energy_ha();
        if (have_beta)
        {
            kinetic_k += beta[k].kinetic_ha();
            thermostat_k += beta[k].thermostat_energy_ha();
        }
        const double weight = k < last_.k_weights.size() ? last_.k_weights[k] : 1.0 / static_cast<double>(nk);
        kinetic += weight * kinetic_k;
        thermostat += weight * thermostat_k;
    }
    publish_electronic_(step.frame, kinetic, thermostat);
}

void GPWEvaluator::seed_car_parrinello_(const CarParrinelloMode& mode)
{
    if (!last_.converged || last_.C.size() == 0)
    {
        throw std::runtime_error("GPWEvaluator: cpmd seed requires a converged SCF with "
                                 "occupied MO coefficients");
    }
    const auto seed = [&mode](const linalg::RealMatrix& C, int n_occ, const char* channel) {
        if (n_occ < 1 || C.size() == 0 || static_cast<int>(C.shape(1)) < n_occ)
        {
            throw std::runtime_error(std::string("GPWEvaluator: CPMD seed needs at least one occupied ") + channel +
                                     " orbital and its coefficients");
        }
        auto propagator = make_propagator<electronic::Cpmd>(mode);
        propagator.seed(occupied_block(C, n_occ));
        return propagator;
    };
    if (!method_.is_uks())
    {
        cpmd_ = seed(last_.C, method_.n_occ(), "doubly filled");
        return;
    }
    cpmd_ = seed(last_.C, method_.n_alpha(), "alpha");
    if (method_.n_beta() > 0)
        cpmd_beta_ = seed(last_.C_beta, method_.n_beta(), "beta");
}

void GPWEvaluator::seed_car_parrinello_k_(const CarParrinelloMode& mode)
{
    if (!last_.converged || last_.n_kpts < 1)
        throw std::runtime_error("GPWEvaluator: multi-k cpmd seed requires a converged multi-k SCF");
    // Each (k, spin) channel has its own thermostat, which regulates its own
    // T_e toward the full K0 as for UKS at Γ; the totals stay k-weighted.
    const auto seed = [&](const std::vector<linalg::CplxMatrix>& C_k, int n_occ, const char* channel) {
        if (n_occ < 1 || static_cast<int>(C_k.size()) != last_.n_kpts)
        {
            throw std::runtime_error(std::string("GPWEvaluator: multi-k CPMD seed needs the ") + channel +
                                     " orbitals of every k point");
        }
        std::vector<electronic::CpmdCplx> propagators;
        propagators.reserve(C_k.size());
        for (const auto& C : C_k)
        {
            auto& propagator = propagators.emplace_back(make_propagator<electronic::CpmdCplx>(mode));
            propagator.seed(internal::occupied_columns(C, n_occ));
        }
        return propagators;
    };
    if (!method_.is_uks())
    {
        cpmd_k_ = seed(last_.C_k, method_.n_occ(), "doubly filled");
        return;
    }
    cpmd_k_ = seed(last_.C_k, method_.n_alpha(), "alpha");
    if (method_.n_beta() > 0)
        cpmd_k_beta_ = seed(last_.C_k_beta, method_.n_beta(), "beta");
}

// ── Second-generation Car–Parrinello (ASPC + partial SCF) ────────────────
// Cold steps (insufficient history): full max_iter SCF, record P.
// Warm steps: ASPC predict → SCF with corrector budget → forces at that
// density → Kolafa correct + record (Kühne PRL 98, 066401 (2007)).
// Γ RKS: total real P. Γ UKS: dual real P_α / P_β.
// multi-k RKS: complex P_k per k. multi-k UKS: dual P_k^α / P_k^β.

void GPWEvaluator::second_gen_k_(const Step& step, const SecondGenMode& mode)
{
    const bool uks = method_.is_uks();
    // All k share the MD step count; require every channel warm.
    const bool predicted =
        predict_all(sgcp_aspc_k_, sgcp_guess_p_k_) && (!uks || (sgcp_aspc_k_beta_.size() == sgcp_aspc_k_.size() &&
                                                                predict_all(sgcp_aspc_k_beta_, sgcp_guess_p_k_beta_)));
    {
        const IterationCap corrector(method_, predicted ? mode.corrector_max_iter : method_.max_iter());
        last_ = GpwDftAccess::run(method_, step.atoms, /*guess_C=*/nullptr, /*guess_P=*/nullptr,
                                  /*guess_P_beta=*/nullptr, predicted ? &sgcp_guess_p_k_ : nullptr,
                                  predicted && uks ? &sgcp_guess_p_k_beta_ : nullptr);
    }
    // Only the predicted steps run on a fixed corrector budget.
    if (!predicted)
        internal::require_converged(last_, method_.max_iter());

    const auto nk = static_cast<std::size_t>(last_.n_kpts);
    const auto record = [&](std::vector<electronic::ASPCPredictorCplx>& history,
                            const std::vector<linalg::CplxMatrix>& P_k, const std::vector<linalg::CplxMatrix>& guess) {
        if (history.size() != nk)
            history.assign(nk, electronic::ASPCPredictorCplx(mode.order));
        for (std::size_t k = 0; k < nk; ++k)
        {
            linalg::CplxMatrix corrected;
            if (predicted)
                history[k].correct(P_k[k], guess[k], corrected);
            history[k].record(predicted ? corrected : P_k[k]);
        }
    };
    if (nk > 0 && last_.P_k.size() == nk && (!uks || last_.P_k_beta.size() == nk))
    {
        record(sgcp_aspc_k_, last_.P_k, sgcp_guess_p_k_);
        if (uks)
            record(sgcp_aspc_k_beta_, last_.P_k_beta, sgcp_guess_p_k_beta_);
    }
    else
    {
        sgcp_aspc_k_.clear();
        sgcp_aspc_k_beta_.clear();
    }
    add_energy_(step.frame);

    if (step.want_forces)
    {
        // Partial SCF may leave converged=false; these are the forces at the
        // corrector state.
        if (nk == 0 || last_.C_occ_k.size() != nk || last_.eps_k.size() != nk || last_.P_k.size() != nk)
        {
            throw std::runtime_error("GPWEvaluator: multi-k second_gen_cp force path needs "
                                     "P_k / C_occ_k / eps_k from the corrector SCF");
        }
        if (uks && (last_.P_k_beta.size() != nk || last_.C_occ_k_beta.size() != nk || last_.eps_k_beta.size() != nk))
        {
            throw std::runtime_error("GPWEvaluator: multi-k UKS second_gen_cp force path "
                                     "needs dual-spin k payloads from the corrector SCF");
        }
        add_forces_to_frame(step.frame, forces_at_corrector_());
    }
}

void GPWEvaluator::second_gen_(const Step& step, const SecondGenMode& mode)
{
    if (!sgcp_aspc_)
        throw std::logic_error("GPWEvaluator: second_gen_cp Γ path missing ASPC state");
    const bool uks = method_.is_uks();
    xt::xtensor<double, 2> guess;
    xt::xtensor<double, 2> guess_beta;
    // Both channels must be warm together (shared MD step count).
    const bool predicted =
        sgcp_aspc_->predict(guess) && (!uks || (sgcp_aspc_beta_ && sgcp_aspc_beta_->predict(guess_beta)));
    if (predicted)
    {
        // ASPC is row-major, the method column-major.
        sgcp_guess_p_ = guess;
        if (uks)
            sgcp_guess_p_beta_ = guess_beta;
    }
    {
        const IterationCap corrector(method_, predicted ? mode.corrector_max_iter : method_.max_iter());
        last_ =
            GpwDftAccess::run(method_, step.atoms, last_.C.size() > 0 ? &last_.C : nullptr,
                              predicted ? &sgcp_guess_p_ : nullptr, predicted && uks ? &sgcp_guess_p_beta_ : nullptr);
    }
    // Only the predicted steps run on a fixed corrector budget.
    if (!predicted)
        internal::require_converged(last_, method_.max_iter());

    if (last_.P.size() > 0 && !uks && (last_.H_ks.size() == 0 || last_.S.size() == 0))
    {
        // The forces at the density need H_ks and S. After DIIS one
        // evaluation at that density gives them; OT exports its own.
        if (method_.use_ot())
        {
            throw std::runtime_error("GPWEvaluator: second_gen_cp OT corrector did not "
                                     "export H_ks/S (required for forces at density)");
        }
        const IterationCap fixed_density(method_, 0);
        auto at_density = GpwDftAccess::run(method_, step.atoms, /*guess_C=*/nullptr, &last_.P);
        last_.H_ks = std::move(at_density.H_ks);
        last_.S = std::move(at_density.S);
    }

    const auto record = [predicted](electronic::ASPCPredictor& history, const linalg::RealMatrix& P,
                                    const xt::xtensor<double, 2>& guess_in) {
        if (P.size() == 0)
        {
            history.reset();
            return;
        }
        const xt::xtensor<double, 2> scf = P;
        xt::xtensor<double, 2> corrected;
        if (predicted)
            history.correct(scf, guess_in, corrected);
        history.record(predicted ? corrected : scf);
    };
    record(*sgcp_aspc_, last_.P, guess);
    if (uks && sgcp_aspc_beta_)
        record(*sgcp_aspc_beta_, last_.P_beta, guess_beta);
    add_energy_(step.frame);
    if (step.want_forces)
        add_forces_to_frame(step.frame, second_gen_forces_());
}

std::vector<std::array<double, 3>> GPWEvaluator::second_gen_forces_() const
{
    if (method_.is_uks())
    {
        if (last_.P.size() == 0 || last_.C.size() == 0 || last_.eps.empty() || last_.P_beta.size() == 0 ||
            last_.C_beta.size() == 0 || last_.eps_beta.empty())
        {
            throw std::runtime_error("GPWEvaluator: second_gen_cp UKS force path needs "
                                     "P/C/eps for both spins from the corrector SCF");
        }
        return forces_at_corrector_();
    }
    if (last_.C.size() == 0 || last_.P.size() == 0)
        throw std::runtime_error("GPWEvaluator: second_gen_cp force path needs P and C from the corrector SCF");
    if (method_.use_ot() && !last_.eps.empty())
        return forces_at_corrector_();
    if (last_.H_ks.size() == 0)
        throw std::runtime_error("GPWEvaluator: second_gen_cp force path needs H_ks from the corrector SCF");
    return internal::gpw_forces_at_density(GpwDftAccess::geometry(method_), method_, last_.P,
                                           occupied_block(last_.C, method_.n_occ()), last_.H_ks);
}

// ── Zero-SCF linearized XL-BOMD (shadow Born–Oppenheimer forces) ─────────
// After the cold full-SCF seed (xl history ready): one H[n] build from
// the auxiliary density n, one diagonalization → D = q[n], shadow
// energy E = Tr(H D) − Tr(H n) + E_KS[n], forces at (D, H[n]). No
// iterative SCF (iters = 0). Γ UKS is spin-diagonal: dual auxiliary
// densities n^α/n^β, one dual-KS build, one diagonalization per spin
// (occ 1), E = Σ_σ [Tr(H^σ D^σ) − Tr(H^σ n^σ)] + E_KS[n^α,n^β].
// The cold seed is the SCF of `solve_`, whose first advance fills the
// histories with the converged densities.

void GPWEvaluator::shadow_(const Step& step)
{
    const bool uks = method_.is_uks();
    const int n_occ = uks ? method_.n_alpha() : method_.n_occ();
    if (!xl_ || (uks && !xl_beta_))
        throw std::logic_error("GPWEvaluator: a shadow step needs seeded density histories");
    auto& history = *xl_;
    auto* history_beta = uks ? &*xl_beta_ : nullptr;
    {
        const IterationCap fixed_density(method_, 0);
        last_ = GpwDftAccess::run(method_, step.atoms, /*guess_C=*/nullptr, &history.aux(),
                                  history_beta ? &history_beta->aux() : nullptr);
    }
    if (last_.H_ks.size() == 0 || last_.S.size() == 0 || last_.P.size() == 0 ||
        (uks && (last_.H_ks_beta.size() == 0 || last_.P_beta.size() == 0)))
    {
        throw std::runtime_error("GPWEvaluator: xl_bomd_linearized fixed-density step needs "
                                 "H_ks (+H_ks_beta for UKS), S, and P from max_iter=0");
    }

    const int nb = static_cast<int>(last_.H_ks.shape(0));
    // One diagonalization of H[n] gives D = q[n].
    auto [eps, C] = linalg::diagonalize_fock_generalized(last_.H_ks, last_.S);
    const linalg::RealMatrix D = linalg::build_density_matrix(C, n_occ, nb, uks ? 1.0 : 2.0);
    double shadow = trace_product(last_.H_ks, D) - trace_product(last_.H_ks, last_.P);
    linalg::RealMatrix D_beta;
    if (uks)
    {
        auto [eps_beta, C_beta] = linalg::diagonalize_fock_generalized(last_.H_ks_beta, last_.S);
        D_beta = linalg::build_density_matrix(C_beta, method_.n_beta(), nb, 1.0);
        shadow += trace_product(last_.H_ks_beta, D_beta) - trace_product(last_.H_ks_beta, last_.P_beta);
        last_.s2 = spin_squared(C, method_.n_alpha(), C_beta, method_.n_beta(), last_.S);
        last_.P_beta = D_beta;
        last_.C_beta = std::move(C_beta);
        last_.eps_beta.assign(eps_beta.begin(), eps_beta.end());
    }
    last_.e_total = shadow + last_.e_total;
    last_.P = D;
    last_.C = std::move(C);
    last_.eps.assign(eps.begin(), eps.end());
    last_.converged = true; // stationary for the shadow functional
    last_.iters = 0;

    if (!step.initializing)
    {
        history.advance(D);
        if (history_beta)
            history_beta->advance(D_beta);
    }
    add_energy_(step.frame);

    if (step.want_forces)
    {
        // Forces of U(R,n) at fixed n: density D, KS matrix H[n].
        const auto& geometry = GpwDftAccess::geometry(method_);
        const linalg::RealMatrix C_occ = occupied_block(last_.C, n_occ);
        add_forces_to_frame(step.frame, uks ? internal::gpw_forces_at_density(
                                                  geometry, method_, D, C_occ, last_.H_ks, D_beta,
                                                  occupied_block(last_.C_beta, method_.n_beta()), last_.H_ks_beta)
                                            : internal::gpw_forces_at_density(geometry, method_, D, C_occ, last_.H_ks));
    }
    // The stress of the shadow functional: fixed P = D and W from the
    // eigenpairs of H[n].
    if (step.want_stress)
        add_stress_at_state_(step.frame);
}

// The same with k points: one KS build at the auxiliary densities {n_k},
// one generalized diagonalization per (k, σ) → D_k^σ = q[n], k-weighted
// shadow energy
//   E = Σ_k w_k Σ_σ Re Tr[H_k^σ[n] (D_k^σ − n_k^σ)] + E_KS[n],
// and forces from the (D_k, ε_k, C_k^occ) payload on the k-path assembly.

void GPWEvaluator::shadow_k_(const Step& step)
{
    const bool uks = method_.is_uks();
    const int n_occ = uks ? method_.n_alpha() : method_.n_occ();
    if (n_occ < 1)
        throw std::runtime_error("GPWEvaluator: linearized XL-BOMD needs an occupied orbital");
    const std::size_t nk = xl_k_.size();
    auxiliary_densities(xl_k_, xl_guess_p_k_);
    if (uks)
        auxiliary_densities(xl_k_beta_, xl_guess_p_k_beta_);
    {
        const IterationCap fixed_density(method_, 0);
        last_ = GpwDftAccess::run(method_, step.atoms, /*guess_C=*/nullptr, /*guess_P=*/nullptr,
                                  /*guess_P_beta=*/nullptr, &xl_guess_p_k_, uks ? &xl_guess_p_k_beta_ : nullptr);
    }
    if (static_cast<std::size_t>(last_.n_kpts) != nk || last_.H_ks_k.size() != nk || last_.S_k.size() != nk ||
        last_.k_weights.size() != nk || (uks && last_.H_ks_k_beta.size() != nk))
    {
        throw std::runtime_error("GPWEvaluator: multi-k xl_bomd_linearized fixed-density step "
                                 "needs H_ks_k (+H_ks_k_beta for UKS), S_k and k_weights from "
                                 "max_iter=0");
    }

    last_.eps_k.assign(nk, {});
    last_.C_occ_k.assign(nk, {});
    last_.P_k.assign(nk, {});
    if (uks)
    {
        last_.eps_k_beta.assign(nk, {});
        last_.C_occ_k_beta.assign(nk, {});
        last_.P_k_beta.assign(nk, {});
    }
    // Fill one (k, spin) channel; returns Re Tr[H (D − n)].
    const auto diagonalize = [](const linalg::CplxMatrix& H, const internal::KOrth& orth, const linalg::CplxMatrix& n,
                                int occupied, double occupation, std::vector<double>& eps,
                                std::vector<std::complex<double>>& C_occ, linalg::CplxMatrix& D) {
        auto [energies, C] = internal::diagonalize_k(H, orth);
        if (static_cast<int>(C.shape(1)) < occupied)
        {
            throw std::runtime_error("GPWEvaluator: multi-k xl_bomd_linearized: occupied count exceeds the "
                                     "independent basis directions at a k-point");
        }
        D = density_from_cocc(C, occupied, occupation);
        eps = std::move(energies);
        C_occ = flatten_occ(C, occupied);
        return trace_product(H, D) - trace_product(H, n);
    };
    double shadow = 0.0;
    for (std::size_t k = 0; k < nk; ++k)
    {
        const double weight = last_.k_weights[k];
        const internal::KOrth orth(last_.S_k[k], method_.lindep_threshold());
        shadow += weight * diagonalize(last_.H_ks_k[k], orth, xl_guess_p_k_[k], n_occ, uks ? 1.0 : 2.0, last_.eps_k[k],
                                       last_.C_occ_k[k], last_.P_k[k]);
        if (uks)
        {
            shadow += weight * diagonalize(last_.H_ks_k_beta[k], orth, xl_guess_p_k_beta_[k], method_.n_beta(), 1.0,
                                           last_.eps_k_beta[k], last_.C_occ_k_beta[k], last_.P_k_beta[k]);
        }
        if (!step.initializing)
        {
            xl_k_[k].advance(last_.P_k[k]);
            if (uks)
                xl_k_beta_[k].advance(last_.P_k_beta[k]);
        }
    }
    last_.e_total += shadow;
    last_.converged = true; // stationary for the shadow functional
    last_.iters = 0;
    add_energy_(step.frame);

    // The C_k are exact eigenvectors of H_k[n], so the off-BO energy-weighted
    // density W = C (C†HC) C† reduces to the Σ f ε C C† of this assembly.
    if (step.want_forces)
        add_forces_to_frame(step.frame, forces_from_scf_(last_));
    if (step.want_stress)
        add_stress_at_state_(step.frame);
}

// ── Converged SCF: Born–Oppenheimer, plain XL-BOMD and every cold start ──

GPWEvaluator::Guess GPWEvaluator::initial_guess_(bool initializing)
{
    Guess guess;
    // Reuse the previous orbitals; an empty last_.C starts from the core
    // guess. k points have no real C to start from.
    const bool gamma = last_.n_kpts == 0;
    if (gamma && last_.C.size() > 0)
        guess.C = &last_.C;

    // XL-BOMD: the propagated auxiliary density starts the SCF (Niklasson
    // dissipative recursion, seeded on the first step).
    if (!initializing && xl_ && xl_->ready())
        guess.P = &xl_->aux();
    if (!initializing && xl_beta_ && xl_beta_->ready())
        guess.P_beta = &xl_beta_->aux();
    if (!initializing && !xl_k_.empty() && xl_k_[0].ready())
    {
        auxiliary_densities(xl_k_, xl_guess_p_k_);
        guess.P_k = &xl_guess_p_k_;
        if (xl_k_beta_.size() == xl_k_.size() && xl_k_beta_[0].ready())
        {
            auxiliary_densities(xl_k_beta_, xl_guess_p_k_beta_);
            guess.P_k_beta = &xl_guess_p_k_beta_;
        }
    }
    if (!last_.converged)
        return guess;

    // Otherwise the converged densities of the previous step. UKS needs both
    // spins: C alone seeds the two spins from α-like columns, which is a cold
    // open-shell start, and the k path refuses a partial spin guess.
    // Pointers into `last_` stay valid through `run`, whose result is copied
    // into `last_` only after it returns.
    const bool uks = method_.is_uks();
    if (guess.P == nullptr && gamma && last_.P.size() > 0 && (!uks || last_.P_beta.size() > 0))
    {
        guess.P = &last_.P;
        if (uks)
            guess.P_beta = &last_.P_beta;
    }
    const auto nk = static_cast<std::size_t>(last_.n_kpts);
    if (guess.P_k == nullptr && !gamma && last_.P_k.size() == nk && (!uks || last_.P_k_beta.size() == nk))
    {
        guess.P_k = &last_.P_k;
        if (uks)
            guess.P_k_beta = &last_.P_k_beta;
    }
    return guess;
}

void GPWEvaluator::advance_xl_(const XlBomdMode& mode)
{
    if (xl_)
    {
        // Discontinuity: never propagate an unconverged D.
        advance_or_reset(*xl_, last_.P, last_.converged);
        if (xl_beta_)
            advance_or_reset(*xl_beta_, last_.P_beta, last_.converged && last_.P.size() > 0);
    }
    if (last_.n_kpts < 1)
        return;
    const auto nk = static_cast<std::size_t>(last_.n_kpts);
    const bool uks = method_.is_uks();
    if (!last_.converged || last_.P_k.size() != nk || (uks && last_.P_k_beta.size() != nk))
    {
        xl_k_.clear();
        xl_k_beta_.clear();
        return;
    }
    const auto advance = [&](std::vector<electronic::XlBomdCplx>& propagators,
                             const std::vector<linalg::CplxMatrix>& P_k) {
        if (propagators.size() != nk)
            propagators.assign(nk, electronic::XlBomdCplx(mode.order));
        for (std::size_t k = 0; k < nk; ++k)
            propagators[k].advance(P_k[k]);
    };
    advance(xl_k_, last_.P_k);
    if (uks)
        advance(xl_k_beta_, last_.P_k_beta);
}

void GPWEvaluator::solve_(const Step& step)
{
    const Guess guess = initial_guess_(step.initializing);
    last_ = GpwDftAccess::run(method_, step.atoms, guess.C, guess.P, guess.P_beta, guess.P_k, guess.P_k_beta);
    const auto* const xl_mode = std::get_if<XlBomdMode>(&mode_);
    if (!step.initializing && xl_mode != nullptr)
        advance_xl_(*xl_mode);
    internal::require_converged(last_, method_.max_iter());
    add_energy_(step.frame);
    if (step.want_forces)
        add_forces_to_frame(step.frame, forces_from_scf_(last_));

    // The converged orbitals start Car–Parrinello dynamics at rest, so both
    // electronic energies are 0.
    if (const auto* cp_mode = std::get_if<CarParrinelloMode>(&mode_))
    {
        if (method_.uses_kpath())
        {
            seed_car_parrinello_k_(*cp_mode);
        }
        else
        {
            seed_car_parrinello_(*cp_mode);
        }
        publish_electronic_(step.frame, 0.0, 0.0);
    }

    if (step.want_stress && stress_use_fd_)
    {
        last_stress_ha_ = internal::gpw_stress_fd_impl(step.atoms, method_, method_.stress_strain_h(),
                                                       method_.stress_axes(), last_.C.size() > 0 ? &last_.C : nullptr);
        add_stress_to_frame(step.frame, last_stress_ha_);
    }
    else if (step.want_stress)
    {
        add_stress_at_state_(step.frame);
    }
}

} // namespace ATV::cpu::gpw
