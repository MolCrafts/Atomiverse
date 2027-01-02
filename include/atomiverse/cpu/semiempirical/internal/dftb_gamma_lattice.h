/// @file cpu/semiempirical/internal/dftb_gamma_lattice.h
/// @brief **PRIVATE WORKSPACE** — the geometry-fixed SCC charge kernel
///        \f$\gamma_{AB}\f$, Ewald-summed under periodic boundaries.
///
/// \f$\gamma\f$ is a function of the geometry alone: within one SCC solve the
/// charges move and \f$\gamma\f$ does not. This type builds it **once** and
/// then answers \f$V_A=\sum_B\gamma_{AB}\Delta q_B\f$ and
/// \f$E^{(2)}=\tfrac12\sum_{AB}\gamma_{AB}\Delta q_A\Delta q_B\f$ by dense
/// matrix algebra.
///
/// ## Why Ewald
///
/// \f[
///   \gamma_{AB}(R) = \frac{1}{R} - S(\tau_A,\tau_B,R), \qquad
///   \gamma_{AA} = U_A
/// \f]
///
/// The short-range piece \f$S\f$ (Elstner `expGamma`, `dftb_gamma.h`) decays
/// exponentially and is safe to truncate. The \f$1/R\f$ piece is **not**: its
/// lattice sum is only conditionally convergent, and cutting it at a sphere leaves a \f$\gamma\f$ that
/// is not positive definite. It is therefore a standard Ewald sum with a neutralising background, with
/// the reciprocal tables of `ATV::longrange::EwaldSum`.
///
/// From the published DFTB2 functional (Elstner et al., *Phys. Rev. B* **58**,
/// 7260 (1998), DOI 10.1103/PhysRevB.58.7260) and Ewald's lattice sum (P. P.
/// Ewald, *Ann. Phys.* **369**, 253 (1921), DOI 10.1002/andp.19213690304).
///
/// ## Matrix assembly
///
/// With \f$\sum_T'\f$ excluding \f$(A{=}B,\,T{=}0)\f$ and \f$k\f$ running over
/// the positive reciprocal hemisphere (`EwaldSum` convention, prefactor
/// \f$4\pi/V\f$):
///
/// \f[
///   \gamma_{AB} = \underbrace{\delta_{AB}U_A}_{\text{on-site}}
///   \; \underbrace{-\sum_T{}' S(\tau_A,\tau_B,r)}_{\text{short range}}
///   \; +\; C\Big[ \sum_T{}' \frac{\mathrm{erfc}(\alpha r)}{r}
///        + \frac{8\pi}{V}\sum_k w_k\cos(\mathbf k\!\cdot\!\mathbf R_{AB})
///        - \frac{\pi}{\alpha^2 V}
///        - \delta_{AB}\frac{2\alpha}{\sqrt\pi} \Big]
/// \f]
///
/// with \f$C=\f$ `units::coulomb` [eV·Å], \f$w_k=e^{-k^2/4\alpha^2}/k^2\f$.
/// The factor \f$8\pi/V\f$ (not \f$4\pi/V\f$) is the half-sphere sum written
/// as a symmetric quadratic form.
///
/// ## Cluster mode
///
/// `periodic = false` reproduces an isolated molecule: no images, no Ewald,
/// \f$\gamma_{AB}=\gamma(R_{AB})\f$ directly. It is a different Hamiltonian
/// from a supercell — not an approximation of one.
///
/// ## Cost
///
/// Storage is dense \f$N^2\f$ doubles (9.5 MB at N = 1088).
///
/// Units: positions [Å], Hubbard U
/// [eV], \f$\gamma\f$ [eV], \f$\alpha\f$ [1/Å].
#pragma once

#include <cstddef>
#include <ranges>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/longrange/ewald_sum.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu::semiempirical::internal
{

class DftbImages;

/// @brief Dense geometry-fixed SCC charge kernel \f$\gamma_{AB}\f$ [eV].
class GammaLattice
{
  public:
    /// @brief Build \f$\gamma\f$ for one geometry.
    /// @param n_at         Atom count (> 0).
    /// @param u_eV         Per-atom Hubbard U [eV], length @p n_at.
    /// @param x            Cartesian x [Å], length @p n_at.
    /// @param y            Cartesian y [Å], length @p n_at.
    /// @param z            Cartesian z [Å], length @p n_at.
    /// @param box          Cell; read only when @p periodic.
    /// @param periodic     True for a 3-D lattice (Ewald), false for an
    ///                     isolated cluster (no images).
    /// @param real_cutoff Ewald real-space cutoff [Å]; must be > 0. Also sets
    ///                     \f$\alpha\f$ through the usual heuristic.
    /// @param accuracy     Ewald relative accuracy in (0, 1), sets \f$|k|\f$.
    /// @param molecule Full owned rows, borrowed for the lifetime of a cluster kernel.
    /// @throws std::invalid_argument on a non-positive count or cutoff, or an
    ///         accuracy outside (0, 1).
    /// @throws std::runtime_error when @p periodic and the cell has
    ///         non-positive volume.
    GammaLattice(int n_at, const double* u_eV, const double* x, const double* y, const double* z, const cpu::Box& box,
                 bool periodic, double real_cutoff, double accuracy, const PairList* molecule = nullptr);

    /// Molecular shell kernel. Supply one Hubbard energy [eV] per shell,
    /// atomic positions [Angstrom] and a full list covering the molecule.
    GammaLattice(std::vector<int> offsets, std::vector<double> hubbard, const StorageReal* x, const StorageReal* y,
                 const StorageReal* z, const PairList& neighbors);

    /// Ordered partners for the Hamiltonian. Only a lattice includes self-images.
    [[nodiscard]] auto partners(int a) const
    {
        const int count = periodic_ ? n_ : rows_->numneigh[a];
        return std::views::iota(0, count) | std::views::transform([this, a](int k) {
                   return periodic_ ? k : rows_->neighbors[rows_->firstneigh[a] + k];
               });
    }
    [[nodiscard]] int first_site(int atom) const { return offsets_.empty() ? atom : offsets_[atom]; }

    /// One orientation of each bond, shared by the SCC and orbital gradients.
    [[nodiscard]] auto upper_neighbors(int a) const
    {
        return partners(a) | std::views::filter([a](int b) { return b > a; });
    }

    /// Periodic kernel. Point charges use Bohr. For screened charges pass
    /// the cutoff in Å and call prepare_screened before refresh_points.
    GammaLattice(int atoms, double cutoff, double accuracy);
    /// Range [Å] of the exponential screening for the smallest Hubbard U [eV].
    static double short_range_cutoff(double u_min_eV);
    /// Reserve storage for the given cell and atomic Hubbard energies [eV].
    void prepare_screened(const double* u_eV, const Box& box);
    /// Rebuild reciprocal storage at the neighbor boundary, before force launch.
    void prepare_cell(const Box& box);
    void refresh_points(const double* x, const double* y, const double* z, const Box& box,
                        const DftbImages* images = nullptr);

    /// @brief Charge site count (atoms or shells).
    [[nodiscard]] int size() const noexcept { return n_; }

    /// @brief \f$\gamma_{AB}\f$ [eV].
    [[nodiscard]] double pair(int a, int b) const
    {
        return g_[static_cast<std::size_t>(a) * static_cast<std::size_t>(n_) + static_cast<std::size_t>(b)];
    }

    /// @brief Row pointer \f$\gamma_{A\cdot}\f$ [eV] — for a caller's own
    ///        contraction.
    [[nodiscard]] const double* row(int a) const
    {
        return g_.data() + static_cast<std::size_t>(a) * static_cast<std::size_t>(n_);
    }

    /// @brief SCC potential \f$V_A=\sum_B\gamma_{AB}\Delta q_B\f$ [eV].
    /// @param dq Mulliken fluctuations [e], length `size()`.
    /// @param a Atom A.
    /// @return \f$V_A\f$ [eV].
    [[nodiscard]] double potential(std::span<const double> dq, int a) const;

    /// @brief \f$E^{(2)}=\tfrac12\sum_{AB}\gamma_{AB}\Delta q_A\Delta q_B\f$
    ///        [eV].
    /// @param dq Mulliken fluctuations [e], length `size()`.
    /// @return Energy [eV].
    [[nodiscard]] double energy(const std::vector<double>& dq) const;

    /// @brief Accumulate the \f$\gamma\f$ share of the nuclear gradient and
    ///        the cell derivative at **fixed** \f$\Delta q\f$.
    ///
    /// Walks the same four pieces as the value (real-space walk, Ewald reciprocal sum, self term,
    /// background term), as \f$F=-\nabla E\f$ requires. Change both together.
    ///
    /// @param dq     Mulliken fluctuations [e], length `size()`.
    /// @param fx     Force x accumulator [eV/Å], length `size()`; nullable.
    /// @param fy     Force y accumulator [eV/Å]; nullable.
    /// @param fz     Force z accumulator [eV/Å]; nullable.
    /// @param dE_de  \f$\partial E^{(2)}/\partial\varepsilon\f$ Voigt
    ///               `(xx,yy,zz,xy,xz,yz)` [eV], accumulated; nullable. The
    ///               off-diagonal entries carry both \f$ij\f$ and \f$ji\f$,
    ///               matching the caller's pair-virial convention
    ///               \f$\sigma=-\mathrm{d}E/\mathrm{d}\varepsilon/\Omega\f$.
    /// @param images Full image rows used for refresh_points, if supplied.
    void add_gradient(const double* dq, double* fx, double* fy, double* fz, double* dE_de,
                      const DftbImages* images = nullptr) const;

    /// @brief Ewald splitting parameter \f$\alpha\f$ [1/Å]; 0 in cluster mode.
    [[nodiscard]] double alpha() const noexcept { return alpha_; }

    /// @brief Whether the lattice sum (Ewald) path was taken.
    [[nodiscard]] bool periodic() const noexcept { return periodic_; }

  private:
    template <class Visit>
    void walk_row(int a, const DftbImages* images, double cutoff_sq, Visit&& visit) const;
    [[nodiscard]] bool same_cell(const Box& box) const;
    void assemble_cluster();
    void add_reciprocal_(double recip_pref);
    void add_cluster_gradient_(const double* dq, double* fx, double* fy, double* fz, double* dE_de) const;
    void add_reciprocal_gradient_(double coulomb, const double* dq, double* fx, double* fy, double* fz,
                                  double* dE_de) const;

    std::vector<double> cs, sn, csw, snw;
    int n_ = 0;
    bool periodic_ = false;
    double alpha_ = 0.0;
    double short_cutoff_ = 0.0;
    double real_cutoff_ = 0.0;
    double volume_ = 0.0;
    Mat3 cell_{};
    int nmax_[3] = {0, 0, 0};
    std::vector<int> offsets_;
    const PairList* rows_ = nullptr;
    std::vector<double> x_, y_, z_, u_;
    std::vector<double> g_;
    longrange::EwaldSum ewald_{1.0, 1.0e-8};
};

} // namespace ATV::cpu::semiempirical::internal
