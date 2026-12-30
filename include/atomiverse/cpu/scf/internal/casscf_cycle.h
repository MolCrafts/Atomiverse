/// @file cpu/scf/internal/casscf_cycle.h
/// @brief One restricted CASSCF macro iteration. Not a public type.
///
/// The product loop is `cpu::scf::CASSCF` (`Driver<mc::Phase>`). This type is
/// the engine that loop calls. One step rotates the orbitals, solves the
/// active-space CI and forms the orbital gradient from the generalized Fock.
/// The rotation generator is bounded inverse BFGS/SR1 for standalone CASSCF and
/// BFGS for the tightly stationary SC-NEVPT2 reference.
///
/// Nothing here sets a converged flag.
#pragma once

#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/casscf_pack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{

/// @brief Orbital state for one restricted CASSCF macro cycle.
///
/// Construction validates the active space and copies the reference MO
/// coefficients. Each later call is one stage. This type does not decide
/// convergence.
struct CasscfCycle
{
    // Standalone optimization uses active-pair blocks (null cache for dense ERIs).
    // NEVPT2 retains a quarter transform (empty span for dense ERIs).
    struct Nevpt2Reference
    {
        std::span<const double> packed;
        double energy_tol;
    };
    struct FixedOrbitals
    {
        const internal::ExactJK* cache;
    };
    using Source = std::variant<const internal::ExactJK*, Nevpt2Reference, FixedOrbitals>;

    /// @brief Active alpha and beta counts after removing doubly occupied core orbitals.
    static std::pair<int, int> active_populations(int orbitals, int electrons, int alpha, int beta);

    /// @brief Validate the active space and copy the reference orbitals.
    /// @param view Integral view with dense ERIs unless supplied by source.
    /// @param det Converged RHF or ROHF determinant.
    /// @param e_scf_ha SCF total energy [Hartree], stored for `e_corr`.
    /// @param ncas_in Active spatial orbitals (dimensionless).
    /// @param nelecas_in Active electrons at the reference spin projection.
    /// @param fractions Root fractions in energy order, empty for ordinary CASSCF.
    /// @param source Coulomb cache for optimized or fixed orbitals, or NEVPT2 pair rows [Ha].
    /// @throws std::invalid_argument on missing ERI, or an
    ///         active space that does not fit the reference.
    CasscfCycle(const internal::IntegralView& view, const SlaterDeterminant& det, double e_scf_ha, int ncas_in,
                int nelecas_in, Source source = nullptr, std::span<const double> fractions = {});

    /// @brief Apply the orbital step stored by the previous `gradient`.
    ///        The first call is the identity (`rotate_mo` with u = 1).
    void rotate();

    /// @brief Active-space CI at the current orbitals (`CASSCF.casci`).
    ///        Caches `e_cas` [Hartree].
    void casci();

    /// @brief Generalized-Fock orbital gradient (`gen_g_hop`). Stores the
    ///        orbital step for the next `rotate`. Sets `gmax`.
    void gradient();

    /// @brief Lowest curvature of the energy at the converged orbitals, with the CI relaxed.
    ///
    /// The products with the orbital Hessian are central differences of the
    /// analytic orbital gradient. The cycle is afterwards at the same orbitals.
    /// @return Lowest eigenvalue [Hartree/rad^2]. Empty without a non-redundant rotation.
    std::optional<double> lowest_curvature();

    /// @brief Transform the optimized active and core densities to the AO basis.
    /// @return Spin-summed AO density in electrons.
    xt::xtensor<double, 2> ao_density();

    /// @brief Orbital residual after `gradient` [Hartree].
    /// @return Packed Fock norm for open shells and ensembles, max |g_pq| otherwise.
    [[nodiscard]] double residual() const { return packed_residual ? orbital_gradient_norm : gmax; }

    internal::IntegralView ints;
    xt::xtensor<double, 2> C;
    xt::xtensor<double, 2> K;
    xt::xtensor<double, 2> h_mo;
    // Sized once for the four AO-to-MO contractions.
    std::span<const double> packed_eri;
    std::vector<double> first, second, third;
    // Restore the symmetric AO pair in each contiguous triangular row.
    static void unpack_pairs(const double* source, double* dest, std::size_t rows, std::size_t n);
    xt::xtensor<double, 4> ijkp; ///< (pk|ij), with p contiguous.
    xt::xtensor<double, 2> h_eff;
    xt::xtensor<double, 4> g_act;
    std::optional<internal::CasscfBfgs> bfgs;
    internal::DenseCiWorkspace ci;
    std::span<const double> weights;
    std::vector<double> root_energies, accepted_ci;
    CiSolution root;
    xt::xtensor<double, 2> root_density, accepted_density;
    xt::xtensor<double, 4> root_pair_density;
    double orbital_gradient_norm = 0;
    double energy_change = std::numeric_limits<double>::infinity();
    double rotation_norm = 0;
    double density_change = std::numeric_limits<double>::infinity();
    xt::xtensor<double, 2> density, fock;
    xt::xtensor<double, 4> active_pair_density, pair_density;
    xt::xtensor<double, 2> active_density; ///< Spin-summed active 1-RDM from gradient().
    std::vector<std::pair<int, int>> pairs;
    std::vector<double> grad; ///< Negative orbital derivatives in pair order [Ha].
    /// @brief SCF total stored at construction [Hartree].
    double e_scf = 0.0;
    /// @brief Last active-space CI energy [Hartree].
    double e_cas = 0.0;
    /// @brief max |g_pq| [Hartree]. Sentinel until `gradient` runs.
    double gmax = 1.0;
    int ncas = 0;
    int nelecas = 0;
    int ncore = 0;
    int n_mo = 0;
    bool packed_residual = false;
    std::optional<internal::CasscfIntegrals> mo;
    xt::xtensor<double, 2> inverse_hessian, accepted_C, curvature;
    std::vector<double> integrals, packed_density, previous_gradient, step, y, by;
    bool rejected = false;
    bool signed_model = false;
    bool have_accepted = false;
    double accepted_energy = 0;
    bool have_step = false;

  private:
    /// @brief Fill `h_eff` and `g_act` from the exact active-pair integrals.
    /// @return Nuclear plus core energy [Ha].
    double active_hamiltonian(internal::CasscfIntegrals& exact);
    /// @brief Fill `h_eff` and `g_act` through the (pk|ij) transformation that NEVPT2 reuses.
    /// @return Nuclear plus core energy [Ha].
    double transformed_active_hamiltonian();
    /// @brief Align the selected roots with the last accepted ones inside degenerate eigenspaces.
    void follow_accepted_roots();
    /// @brief Pair whose negative curvature exceeds every gradient at the RHF seed.
    /// @return Index into `pairs`, or their number when there is none.
    std::size_t seed_instability();
    /// @brief Fill `fock`, `grad`, `gmax` and `orbital_gradient_norm` at the current orbitals and CI.
    void orbital_gradient();
    /// @brief Fixed-CI estimate of the curvature along one pair [Hartree/rad^2].
    /// @param k Index into `pairs`.
    [[nodiscard]] double diagonal_curvature(std::size_t k) const;
    /// @brief Secant update of the inverse orbital Hessian from the last step.
    void update_inverse_hessian();
};

} // namespace ATV::cpu::scf
