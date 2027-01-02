/// @file src/cpu/semiempirical/nddo_solver.cpp
/// @brief NDDO density, Fock extrapolation and analytic forces.

#include "atomiverse/cpu/semiempirical/internal/nddo_solver.h"
#include "nddo_pairs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/pulay_coefficients.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_derivative.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include "atomiverse/cpu/semiempirical/nddo_density.h"
#include "atomiverse/cpu/semiempirical/nddo_fock.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"

namespace ATV::cpu::semiempirical
{

namespace
{

/// Pseudo-diagonalization starts no earlier than this SCF iteration ...
constexpr int kPseudoDiagFirstIteration = 3;
/// ... and only once max|F P − P F| [eV] of the last Fock build is this small.
constexpr double kPseudoDiagCommutatorEv = 0.05;
/// Below this HOMO–LUMO-like gap [eV] first-order mixing is unreliable.
constexpr double kPseudoDiagMinGapEv = 0.5;

double max_abs_delta(const std::vector<double>& a, const std::vector<double>& b)
{
    if (a.size() != b.size())
    {
        throw std::runtime_error("NDDO density delta size mismatch");
    }
    double out = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const double delta = std::abs(a[i] - b[i]);
        if (!std::isfinite(delta))
            throw std::runtime_error("NDDO non-finite density residual");
        out = std::max(out, delta);
    }
    return out;
}

} // namespace

void NDDOSolver::scf_diagonalize()
{
    if (unrestricted_)
    {
        // Both solves are full, so no orbital history crosses spin channels.
        diagonalizer_.diagonalize_packed(scf_fock_diis_, scf_coeff_);
        diagonalizer_.diagonalize_packed(beta_trial_, beta_coeff_);
        return;
    }
    // Diagonalize until the occupied space is nearly settled, then rotate the
    // previous orbitals with BLAS-3 pseudo-diagonalization; any refusal (a
    // small orbital gap, a failed orthonormalization) diagonalizes instead.
    const bool settled = scf_iter_ >= kPseudoDiagFirstIteration && scf_commutator_ <= kPseudoDiagCommutatorEv;
    if (!(settled &&
          diagonalizer_.pseudo_diagonalize_packed(scf_fock_diis_, system_.n_beta, kPseudoDiagMinGapEv, scf_coeff_)))
        diagonalizer_.diagonalize_packed(scf_fock_diis_, scf_coeff_);
}

void NDDOSolver::scf_density()
{
    if (unrestricted_)
    {
        const int n = system_.n_orbitals;
        // Diagonalization consumed the beta trial Fock. Keep the old total
        // in its packed storage while building both spin projectors.
        scf_density_.swap(beta_trial_);
        auto project = [&](const std::vector<double>& coeff, int occupied, std::vector<double>& spin) {
            density_builder_.build_packed(coeff, {n, n, occupied, 1.0, occupied}, scf_density_);
            double trace = 0.0;
            for (int i = 0; i < n; ++i)
                trace += scf_density_[packed_index(i, i)];
            if (!(std::abs(trace - occupied) <= 1e-10))
                throw std::runtime_error("NDDO spin density trace mismatch");
            const double delta = max_abs_delta(spin, scf_density_);
            spin.swap(scf_density_);
            return delta;
        };
        const double alpha_delta = project(scf_coeff_, system_.n_alpha, scf_spin_);
        const double beta_delta = project(beta_coeff_, system_.n_beta, beta_density_);
        for (std::size_t k = 0; k < scf_density_.size(); ++k)
            scf_density_[k] = scf_spin_[k] + beta_density_[k];
        scf_delta_ = std::max({alpha_delta, beta_delta, max_abs_delta(beta_trial_, scf_density_)});
        return;
    }
    NDDODensityInput density_input;
    density_input.mdim = system_.n_orbitals;
    density_input.norbs = system_.n_orbitals;
    density_input.n_occupied = system_.n_beta;
    density_input.n_fractional = system_.n_beta;
    density_input.full_occupancy = 2.0;
    density_input.fractional_occupancy = 0.0;
    // The preceding Fock build has consumed spin_density. Reuse that packed
    // buffer for the next total density, then recycle the previous density as
    // the new half-spin buffer. No third matrix or changed contraction order.
    density_builder_.build_packed(scf_coeff_, density_input, scf_spin_);
    scf_delta_ = max_abs_delta(scf_density_, scf_spin_);
    scf_density_.swap(scf_spin_);
    for (std::size_t i = 0; i < scf_density_.size(); ++i)
        scf_spin_[i] = scf_density_[i] * 0.5;
}

void NDDOSolver::scf_fock()
{
    build_scf_focks_();
    extrapolate_fock_();
}

void NDDOSolver::build_scf_focks_()
{
    fock_builder_.build_into_(system_, scf_x_, scf_y_, scf_z_, scf_hcore_, scf_density_, scf_spin_, scf_fock_,
                              one_center_);
    if (unrestricted_)
    {
        fock_builder_.build_into_(system_, scf_x_, scf_y_, scf_z_, scf_hcore_, scf_density_, beta_density_, beta_fock_,
                                  one_center_);
    }
}

double NDDOSolver::commutator_(const std::vector<double>& fock, const std::vector<double>& density, double* error)
{
    const int n = system_.n_orbitals;
    const auto dim = static_cast<std::size_t>(n);
    diis_f_.resize(dim * dim);
    diis_p_.resize(dim * dim);
    diis_fp_.resize(dim * dim);
    const int n_threads = dense_thread_count_();
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_threads > 1)
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const auto k = packed_index(i, j);
            diis_f_[i * dim + j] = diis_f_[j * dim + i] = fock[k];
            diis_p_[i * dim + j] = diis_p_[j * dim + i] = density[k];
        }
    }
    const char no = 'N';
    const double one = 1.0;
    const double zero = 0.0;
    dgemm_(&no, &no, &n, &n, &n, &one, diis_f_.data(), &n, diis_p_.data(), &n, &zero, diis_fp_.data(), &n);

    double largest = 0.0;
    // Column-major FP(i, j) = fp[i + j n]; strict lower triangle i > j, rows
    // stored consecutively from i(i-1)/2. The max is order independent.
#pragma omp parallel for schedule(static) num_threads(n_threads) reduction(max : largest) if (n_threads > 1)
    for (int i = 1; i < n; ++i)
    {
        std::size_t e = static_cast<std::size_t>(i) * (i - 1) / 2;
        for (int j = 0; j < i; ++j, ++e)
        {
            const double value = diis_fp_[i + j * dim] - diis_fp_[j + i * dim];
            error[e] = value;
            largest = std::max(largest, std::abs(value));
        }
    }
    if (!std::isfinite(largest))
        throw std::runtime_error("NDDO non-finite DIIS commutator");
    return largest;
}

void NDDOSolver::extrapolate_fock_()
{
    // Pulay DIIS on the orthonormal NDDO basis: the residual is the
    // commutator e = F P - P F = F P - (F P)^T (antisymmetric, so its strict
    // lower triangle carries it). Energy and convergence use the
    // unextrapolated F(P); only the next diagonalization sees the mixture.
    const int n_threads = dense_thread_count_();
    // Slot for this vector: append until full, then overwrite the oldest.
    const int slot = diis_count_ < kDiisVectors ? diis_count_ : diis_next_ % kDiisVectors;
    diis_next_ = (slot + 1) % kDiisVectors;
    diis_count_ = std::min(diis_count_ + 1, kDiisVectors);
    auto& error = diis_error_[static_cast<std::size_t>(slot)];
    const auto dim = static_cast<std::size_t>(system_.n_orbitals);
    const auto length = dim * (dim - 1) / 2;
    // Concatenate both residuals so one Gram solve mixes both channels.
    error.resize(unrestricted_ ? 2 * length : length);
    scf_commutator_ = commutator_(scf_fock_, unrestricted_ ? scf_spin_ : scf_density_, error.data());
    if (unrestricted_)
    {
        beta_history_[slot] = beta_fock_;
        scf_commutator_ = std::max(scf_commutator_, commutator_(beta_fock_, beta_density_, error.data() + length));
    }
    diis_fock_[static_cast<std::size_t>(slot)] = scf_fock_;
    // One serial dot per history vector: deterministic for any thread count.
    const int count = diis_count_;
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_threads > 1)
    for (int k = 0; k < count; ++k)
    {
        const auto& other = diis_error_[static_cast<std::size_t>(k)];
        double dot = 0.0;
        for (std::size_t q = 0; q < error.size(); ++q)
            dot += error[q] * other[q];
        diis_gram_[slot * kDiisVectors + k] = dot;
        diis_gram_[k * kDiisVectors + slot] = dot;
    }

    scf_fock_diis_ = scf_fock_;
    if (unrestricted_)
        beta_trial_ = beta_fock_;
    const int m = std::min(count, kDiisVectors);
    if (m < 2)
        return;
    decltype(diis_gram_) gram{};
    for (int a = 0; a < m; ++a)
    {
        for (int b = 0; b < m; ++b)
            gram[a * m + b] = diis_gram_[a * kDiisVectors + b];
    }
    std::array<double, kDiisVectors> coefficients{};
    if (!cpu::linalg::try_pulay_coefficients(gram.data(), m, coefficients.data()))
    {
        // Linearly dependent history: restart from the newest vector.
        diis_fock_[0].swap(diis_fock_[static_cast<std::size_t>(slot)]);
        if (unrestricted_)
            beta_history_[0].swap(beta_history_[slot]);
        diis_error_[0].swap(diis_error_[static_cast<std::size_t>(slot)]);
        diis_gram_[0] = diis_gram_[slot * kDiisVectors + slot];
        diis_count_ = 1;
        diis_next_ = 1;
        return;
    }
    if (unrestricted_)
        std::ranges::fill(beta_trial_, 0.0);
    std::ranges::fill(scf_fock_diis_, 0.0);
    for (int k = 0; k < m; ++k)
    {
        const auto& fock = diis_fock_[static_cast<std::size_t>(k)];
        const double c = coefficients[static_cast<std::size_t>(k)];
        for (std::size_t q = 0; q < fock.size(); ++q)
            scf_fock_diis_[q] += c * fock[q];
        if (unrestricted_)
        {
            for (std::size_t q = 0; q < fock.size(); ++q)
                beta_trial_[q] += c * beta_history_[k][q];
        }
    }
}

/// The gradient is first order in the remaining occupied-virtual residual.
/// Relax the orbitals for its contraction only: the accepted projector, its
/// residual and all published SCF data stay as they are.
const std::vector<double>& NDDOSolver::relaxed_projector_(std::vector<double>& trial)
{
    const std::size_t packed_size = scf_density_.size();
    const int n = system_.n_orbitals;
    const NDDODensityInput input{n, n, system_.n_beta, 2., system_.n_beta};
    std::vector<double> spin;
    std::vector<double> fock;
    // In the s/p model the attraction to B is -Z_B (ij|ss_B).
    // Contract it with the Coulomb density before summing distant pairs.
    // Restore the on-site J[Z] once since build_cached uses P-Z there too.
    auto core = scf_hcore_;
    std::vector<double> nuclear(packed_size);
    std::vector<double> zero(packed_size);
    for (const auto& a : system_.atoms)
    {
        nuclear[packed_index(a.first_ao, a.first_ao)] = a.core_charge;
        for (int i = a.first_ao; i <= a.last_ao; ++i)
        {
            for (int j = a.first_ao; j <= i; ++j)
                core[packed_index(i, j)] = i != j ? 0. : (i == a.first_ao ? a.params->uss : a.params->upp);
        }
    }
    core = fock_builder_.add_one_center(system_, core, nuclear, zero);
    auto charge = scf_density_;
    spin = scf_spin_;
    double previous = 1.e-5;
    for (int step = 0; step < 24; ++step)
    {
        for (const auto& a : system_.atoms)
            charge[packed_index(a.first_ao, a.first_ao)] -= a.core_charge;
        fock = fock_builder_.has_two_center_cache(system_)
                   ? fock_builder_.build_cached(system_, core, charge, spin)
                   : fock_builder_.build(system_, scf_x_, scf_y_, scf_z_, core, charge, spin);
        if (!diagonalizer_.pseudo_diagonalize_packed(fock, system_.n_beta, kPseudoDiagMinGapEv, scf_coeff_))
            break;
        density_builder_.build_packed(scf_coeff_, input, spin);
        const double delta = max_abs_delta(step ? trial : scf_density_, spin);
        if (delta > previous)
            break;
        trial.swap(spin);
        if (delta <= 1.e-14)
        {
            return trial;
        }
        previous = delta;
        spin.resize(packed_size);
        for (std::size_t k = 0; k < packed_size; ++k)
            spin[k] = 0.5 * trial[k];
        charge = trial;
    }
    return scf_density_;
}

ATV::semiempirical::NDDOResult& NDDOSolver::compute_forces(cpu::Frame& frame)
try
{
    if (!built_)
    {
        throw std::runtime_error("NDDOSolver::compute_forces called before build()");
    }
    const auto packed_size = static_cast<std::size_t>(system_.n_orbitals) * (system_.n_orbitals + 1) / 2;
    if (!result_.converged || scf_density_.size() != packed_size || scf_spin_.size() != packed_size)
    {
        throw std::runtime_error("NDDOSolver::compute_forces requires a converged SCF density");
    }
    if (frame.nlocal() != n_atoms_)
    {
        throw std::runtime_error("NDDOSolver::compute_forces atom count mismatch");
    }
    std::vector<double> trial;
    const std::vector<double>& projector = unrestricted_ ? scf_density_ : relaxed_projector_(trial);
    // Contract all three analytic Cartesian derivatives together.
    const std::array<const StorageReal*, 3> coordinates{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    const internal::NddoPairs pairs(system_);
    const int n_threads = force_thread_count_();
    force_threads_.resize(static_cast<std::size_t>(n_threads));
    std::exception_ptr failure;
#pragma omp parallel num_threads(n_threads) if (n_threads > 1)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& scratch = force_threads_[static_cast<std::size_t>(tid)];
        scratch.forces.assign(3 * static_cast<std::size_t>(n_atoms_), 0.0);
        scratch.pair.method = system_.method;
        scratch.pair.atoms.resize(2);
#pragma omp for schedule(static, 1)
        for (int i = 1; i < n_atoms_; ++i)
        {
            try
            {
                for (int j : pairs.lower(i))
                    accumulate_pair_force_(i, j, coordinates, projector, scratch.pair, scratch.forces);
            }
            catch (...)
            {
#pragma omp critical(nddo_force_failure)
                if (!failure)
                    failure = std::current_exception();
            }
        }
    }
    if (failure)
        std::rethrow_exception(failure);
    auto& forces = force_scratch_;
    forces.assign(3 * static_cast<std::size_t>(n_atoms_), 0.0);
    for (int t = 0; t < n_threads; ++t)
    {
        const auto& local = force_threads_[static_cast<std::size_t>(t)].forces;
        for (std::size_t k = 0; k < forces.size(); ++k)
            forces[k] += local[k];
    }
    result_.forces_ev_a.swap(forces);
    return result_;
}
catch (...)
{
    // Method results must not advertise a successful calculation with partial
    // derivatives, even when the caller catches and retries the failure.
    invalidate_result();
    throw;
}

int NDDOSolver::dense_thread_count_() const noexcept
{
#ifdef _OPENMP
    // n² element loops: worthwhile only for a few hundred orbitals and more.
    constexpr int kParallelOrbitals = 256;
    if (system_.n_orbitals >= kParallelOrbitals)
        return std::max(1, omp_get_max_threads());
#endif
    return 1;
}

int NDDOSolver::force_thread_count_() const noexcept
{
#ifdef _OPENMP
    // Pair work is quadratic: below this the thread start-up dominates.
    constexpr int kParallelPairAtoms = 16;
    if (n_atoms_ >= kParallelPairAtoms)
        return std::max(1, omp_get_max_threads());
#endif
    return 1;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one pass contracts every term of the pair
void NDDOSolver::accumulate_pair_force_(int i, int j, const std::array<const StorageReal*, 3>& coordinates,
                                        const std::vector<double>& projector, NDDOSystem& pair,
                                        std::vector<double>& forces) const
{
    std::array<double, 36> pair_density{};
    std::array<double, 36> pair_spin{};
    std::array<double, 36> pair_beta{};
    std::array<std::array<StorageReal, 2>, 3> positions{};
    const auto& ai = system_.atoms[i];
    const auto& aj = system_.atoms[j];
    pair.atoms[0] = aj;
    pair.atoms[0].first_ao = 0;
    pair.atoms[0].last_ao = aj.n_orbitals - 1;
    pair.atoms[1] = ai;
    pair.atoms[1].first_ao = aj.n_orbitals;
    pair.atoms[1].last_ao = aj.n_orbitals + ai.n_orbitals - 1;
    pair.n_orbitals = aj.n_orbitals + ai.n_orbitals;
    const int n = pair.n_orbitals;
    for (int mu = 0; mu < n; ++mu)
    {
        const int global_mu = mu < aj.n_orbitals ? aj.first_ao + mu : ai.first_ao + mu - aj.n_orbitals;
        for (int nu = 0; nu <= mu; ++nu)
        {
            const int global_nu = nu < aj.n_orbitals ? aj.first_ao + nu : ai.first_ao + nu - aj.n_orbitals;
            const auto local = packed_index(mu, nu);
            const auto global = packed_index(global_mu, global_nu);
            pair_density[local] = projector[global];
            pair_spin[local] = unrestricted_ ? scf_spin_[global] : 0.5 * projector[global];
            if (unrestricted_)
                pair_beta[local] = beta_density_[global];
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        positions[d][0] = coordinates[d][j];
        positions[d][1] = coordinates[d][i];
    }
    const std::array<double, 3> xi{positions[0][1], positions[1][1], positions[2][1]};
    const std::array<double, 3> xj{positions[0][0], positions[1][0], positions[2][0]};
    const auto dh = internal::hcore_pair_derivative(pair, xi, xj);
    const auto dw = internal::two_center_integral_derivative(pair, positions[0].data(), positions[1].data(),
                                                             positions[2].data(), 1, 0);
    for (int d = 0; d < 3; ++d)
    {
        double gradient = dh[d].nuclear_repulsion_ev;
        for (int mu = 0; mu < n; ++mu)
        {
            for (int nu = 0; nu <= mu; ++nu)
            {
                const auto k = packed_index(mu, nu);
                gradient += (mu == nu ? 1.0 : 2.0) * pair_density[k] * dh[d].packed_hcore[k];
            }
        }
        int ip = 0;
        for (int a = 0; a < ai.n_orbitals; ++a)
        {
            for (int b = 0; b <= a; ++b, ++ip)
            {
                const int aa = aj.n_orbitals + a;
                const int bb = aj.n_orbitals + b;
                const double mi = a == b ? 1.0 : 2.0;
                int jp = 0;
                for (int c = 0; c < aj.n_orbitals; ++c)
                {
                    for (int e = 0; e <= c; ++e, ++jp)
                    {
                        const double mj = c == e ? 1.0 : 2.0;
                        const double coulomb = pair_density[packed_index(aa, bb)] * pair_density[packed_index(c, e)];
                        const auto exchange_products = [&](const auto& spin) {
                            return spin[packed_index(aa, c)] * spin[packed_index(bb, e)] +
                                   spin[packed_index(aa, e)] * spin[packed_index(bb, c)];
                        };
                        double exchange = exchange_products(pair_spin);
                        if (unrestricted_)
                            exchange = 0.5 * (exchange + exchange_products(pair_beta));
                        gradient +=
                            mi * mj * (coulomb - exchange) * dw[d][ip * (aj.n_orbitals * (aj.n_orbitals + 1) / 2) + jp];
                    }
                }
            }
        }
        if (!std::isfinite(gradient))
            throw std::runtime_error("NDDO non-finite analytic force");
        forces[3 * i + d] -= gradient;
        forces[3 * j + d] += gradient;
    }
}

} // namespace ATV::cpu::semiempirical
