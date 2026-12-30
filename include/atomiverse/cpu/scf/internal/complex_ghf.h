/// @file cpu/scf/internal/complex_ghf.h
/// @brief Complex two-component Hartree–Fock in the spin-orbital basis.
///
/// The basis is contracted and the X2C transformation is the one-electron one.
///   The modified-Dirac blocks are in spin-orbital form (large–small kinetic
///   coupling, small-component `W/(4c²) − T`). There is no Hessian, no nuclear
///   gradient and no density fitting: the direct build streams shell quartets.
#pragma once

#include <array>
#include <memory>
#include <span>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"

namespace ATV::cpu::scf::internal
{

using ComplexMatrix = xt::xtensor<std::complex<double>, 2>;

/// @brief Cartesian `int1e_spnucsp` quaternion.
///
/// `s` is ⟨p|V|p⟩ (`int1e_pnucp`, symmetric). `x,y,z` are the
/// antisymmetric cross terms ⟨p|V|p⟩_vector = p × (V p).
struct Spnucsp
{
    RealMatrix x;
    RealMatrix y;
    RealMatrix z;
    RealMatrix s;
};

/// @brief ⟨σ·p | V_nuc | σ·p⟩ on real GTOs, four real matrices.
/// @param shells Cartesian shells (Bohr) up to `kMaxLOrbital` inclusive.
/// @param atoms Nuclei (Bohr, charge Z).
Spnucsp int1e_spnucsp(const ShellList& shells, const AtomList& atoms);

/// @brief Spin-orbital embedding of a real AO matrix, `block_diag(A, A)`.
ComplexMatrix block_diag_real(const RealMatrix& a);

/// @brief `x2c._sigma_dot`: (i σ)·w_vec + w_scalar on the 2n spin-orbital
///        pairs. `wx,wy,wz,ws` are n×n.
ComplexMatrix sigma_dot(const RealMatrix& wx, const RealMatrix& wy, const RealMatrix& wz, const RealMatrix& ws);

/// @brief Foldy–Wouthuysen X2C-1e core, `x2c._x2c1e_get_hcore`.
///
/// `t,v,w,s` are already spin-orbital (2 n_ao). `w` is `sigma_dot`
/// of `int1e_spnucsp`. Returns the 2 n_ao electronic hcore [Hartree].
/// @param c Speed of light [a.u.].
ComplexMatrix x2c1e_get_hcore(const ComplexMatrix& t, const ComplexMatrix& v, const ComplexMatrix& w,
                              const ComplexMatrix& s, double c);

/// @brief Generalized Hermitian eigenpair. Eigenvalues ascend.
///        Eigenvectors are columns and metric-normalized.
struct GenEigen
{
    std::vector<double> w;
    ComplexMatrix V;
};

/// @brief Zero matrix, `n` by `m`.
ComplexMatrix zeros(int n, int m);

/// @brief Conjugate transpose.
ComplexMatrix adjoint(const ComplexMatrix& a);

/// @brief Product `a * b`.
/// @throws std::invalid_argument when the inner dimensions differ.
ComplexMatrix mul(const ComplexMatrix& a, const ComplexMatrix& b);

/// @brief Replace `a` by its Hermitian part. The diagonal is made real.
void hermitize(ComplexMatrix& a);

/// @brief Real part of Σ_ij H_ij P_ji.
double real_trace_ji(const ComplexMatrix& h, const ComplexMatrix& p);

/// @brief Solve H v = ε M v. Refuses a metric eigenvalue at or below `tol`.
GenEigen eigh_generalized(const ComplexMatrix& h, const ComplexMatrix& m, double tol);

/// @brief Mix one window of Hermitian Focks into out, retaining the newest on singular histories.
void pulay(std::span<const ComplexMatrix> fock, std::span<const ComplexMatrix> error, ComplexMatrix& out);

/// @brief Spherical transform cᵀ M c.
RealMatrix sandwich(const RealMatrix& m, const RealMatrix& c2s);

/// @brief Length-8 CDIIS window. Shared by complex GHF and DHF.
class HermitianDiis
{
  public:
    static constexpr int window = 8;

    /// @brief Clear the history and size its square matrices for n spinors.
    void reset(int n);

    /// @brief Save the unmixed Fock and F P S − S P F, then mix in place.
    /// @param fock Hermitian Fock matrix [Hartree].
    /// @param density Spinor density P.
    /// @param overlap Spinor overlap S.
    void next(ComplexMatrix& fock, const ComplexMatrix& density, const ComplexMatrix& overlap);

    /// @brief Mix in place using a commutator already projected into an orthonormal basis.
    void next(ComplexMatrix& fock, const ComplexMatrix& error);

  private:
    void advance(const ComplexMatrix& fock, const ComplexMatrix& input);
    void mix(ComplexMatrix& fock);
    std::array<ComplexMatrix, window> fock_;
    std::array<ComplexMatrix, window> error_;
    int count_ = 0;
};

/// @brief One complex-GHF SCF state. The driver walks it; this type
///        does not decide convergence.
///
/// `x2c` selects the X2C or the non-relativistic `GHF.get_hcore`.
struct ComplexGhfCycle;

/// @brief Destroy a cycle allocated by `complex_ghf_cycle_open`.
void complex_ghf_cycle_delete(ComplexGhfCycle* cycle);

/// @brief Owning pointer. The deleter is a function so callers need not
///        see the cycle body.
using ComplexGhfCycleOwner = std::unique_ptr<ComplexGhfCycle, void (*)(ComplexGhfCycle*)>;

/// @brief Assemble hcore, overlap, and the core-Hamiltonian density guess.
/// @param frame Geometry [Å], species in `kAtom_atomic_number`.
/// @param basis Gaussian basis.
/// @param charge Molecular charge [e].
/// @param x2c True: spin-orbital X2C-1e. False: block-diagonal T+V.
ComplexGhfCycleOwner complex_ghf_cycle_open(const Frame& frame, BasisSet basis, int charge, bool x2c);

/// @brief `GHF.get_jk` / `get_veff` and `hf.energy_elec` + `energy_tot`
///        for the current density. Stores the total energy [Hartree].
void complex_ghf_cycle_fock(ComplexGhfCycle& cycle);

/// @brief CDIIS mix of the current Fock (`hf.get_fock` with DIIS on).
void complex_ghf_cycle_mix(ComplexGhfCycle& cycle);

/// @brief `hf.kernel` `eig`: generalized Hermitian diagonalization.
void complex_ghf_cycle_diagonalize(ComplexGhfCycle& cycle);

/// @brief `GHF.get_occ` + `hf.make_rdm1` from the orbitals just diagonalized.
void complex_ghf_cycle_density(ComplexGhfCycle& cycle);

/// @brief Occupied–virtual Frobenius norm of the unmixed Fock [Ha].
double complex_ghf_cycle_residual(const ComplexGhfCycle& cycle);

/// @brief Last total energy [Hartree], nuclear repulsion included.
double complex_ghf_cycle_energy(const ComplexGhfCycle& cycle);

/// @brief |ΔE| [Hartree] against the previous fock energy, or +∞ on the
///        first call. Records the current energy as the next baseline.
///        Does not decide convergence.
double complex_ghf_cycle_delta(ComplexGhfCycle& cycle);

} // namespace ATV::cpu::scf::internal
