/// @file cpu/scf/internal/kpoint_hf.h
/// @brief Periodic k-point restricted Hartree–Fock (FFT density fitting).
///
/// Transplanted from PySCF 2.14.0 (read, not re-derived):
///   - pyscf/pbc/scf/khf.py: `get_occ`, `make_rdm1`, `energy_elec`,
///     `KSCF.get_veff` (vhf = J − ½K), `KRHF`
///   - pyscf/pbc/scf/kuhf.py: `get_occ`, `make_rdm1`, `energy_elec`,
///     `KUHF.get_veff` (J = Ja+Jb, vhf = J−K per spin), `KUHF.nelec`
///   - pyscf/pbc/scf/hf.py: `energy_nuc` (= `cell.ewald`)
///   - pyscf/pbc/df/fft.py: `get_nuc`
///   - pyscf/pbc/df/fft_jk.py: `get_j_kpts`, `get_k_kpts`
///   - pyscf/pbc/tools/pbc.py: `get_coulG` (exxdiv='ewald'), `madelung`,
///     `fft` / `ifft` (NumPy normalization)
///   - pyscf/pbc/gto/cell.py: `estimate_ke_cutoff`, `cutoff_to_mesh`,
///     `ewald`, `make_kpts` (with_gamma, wrap_around off)
///
/// v1 is all-electron s functions on an orthorhombic cell. l > 0 throws
/// naming the missing collocation kernel — no host molecular-ERI fill.
/// KUHF reuses the same FFT J/K; only the spin assembly differs. The
/// iteration lives on `cpu::scf::KUHF` (`Driver<scf::Phase>`), not here.
#pragma once

#include <array>
#include <complex>
#include <memory>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

/// @brief One primitive as PySCF stores it after `cell.build`:
///        libcint contraction coefficient (radial norm included) and l.
struct PgtoSpec {
    int l = 0;
    double alpha = 0.0;
    double c_libcint = 0.0;
};

/// @brief FFT mesh for an orthorhombic cell. PySCF `estimate_ke_cutoff` +
///        `cutoff_to_mesh` at `precision` (default cell.precision = 1e-8).
/// @param L_bohr     Orthorhombic edges [Bohr].
/// @param prims      Primitives (steepest sets the cutoff).
/// @param nprim      Count.
/// @param precision  Integral target (dimensionless threshold).
/// @return Odd mesh {nx,ny,nz}.
std::array<int, 3> fft_mesh_orthorhombic(const double L_bohr[3],
                                         const PgtoSpec* prims, int nprim,
                                         double precision);

/// @brief Real-space lattice cutoff [Bohr] from PySCF `cell._estimate_rcut`
///        on the most diffuse primitive (overlap + kinetic penalty).
double lattice_rcut(const PgtoSpec* prims, int nprim, double precision);

/// @brief Ewald nuclear repulsion [Hartree], PySCF `pbc.gto.cell.ewald`
///        for a 3D orthorhombic cell (Martin App. F2, as corrected there).
/// @param Z       Nuclear charges [e], length `natm`.
/// @param R       Positions [Bohr], `R[a][3]`.
/// @param natm    Atom count.
/// @param L_bohr  Orthorhombic edges [Bohr].
/// @param precision Relative cutoff (PySCF `cell.precision`).
double ewald_nuclear(const double* Z, const double (*R)[3], int natm,
                     const double L_bohr[3], double precision);

/// @brief Γ-centered Monkhorst–Pack points [1/Bohr], PySCF `make_kpts`
///        with `with_gamma_point` and `wrap_around=False` (the library
///        default). Gamma is index 0. `k = s · b`, `b = 2π inv(aᵀ)`.
void monkhorst_kpts(const int nmesh[3], const double L_bohr[3],
                    std::vector<std::array<double, 3>>& k_out);

/// @brief In-place 3D FFT, NumPy `fftn` / `ifftn` normalization and
///        C-order index `iz + nz*(iy + ny*ix)`.
class KpointFft {
  public:
    /// @brief Prepare both transform directions and one scratch grid.
    /// @param mesh Grid dimensions in x, y, z order.
    explicit KpointFft(std::array<int, 3> mesh);
    /// @brief Transform a grid in place using the prepared scratch space.
    /// @param data Complex grid in C order.
    /// @param inverse Apply the normalized inverse when true.
    void transform(std::span<std::complex<double>> data, bool inverse);

    /// @brief Transform between two disjoint grids, overwriting the input.
    /// @param input Source grid, reused as intermediate storage.
    /// @param output Destination grid in C order.
    /// @param inverse Apply the normalized inverse when true.
    void transform(std::span<std::complex<double>> input,
                   std::span<std::complex<double>> output, bool inverse) const;

  private:
    std::array<int, 3> mesh_;
    std::vector<std::complex<double>> scratch_;
    std::vector<std::complex<double>> phase_[3][2];
};

/// @brief Density-independent k-point HF quantities (geometry, basis, Hcore, AO).
///        The SCF step consumes these; it does not rebuild them.
struct KrhfStatic {
    int mesh[3]{};
    int nk = 0;
    int nao = 0;
    int ng = 0;
    int nocc = 0;
    double vol = 0.0;
    double enuc = 0.0;
    std::vector<std::array<double, 3>> kpts;
    std::vector<double> coords;
    std::vector<double> coul_j;
    std::vector<double> coul_k;
    /// AO values, index ((k * ng) + g) * nao + mu.
    std::vector<std::complex<double>> ao;
    /// Core Hamiltonian, index ((k * nao) + mu) * nao + nu.
    std::vector<std::complex<double>> H;
    /// Canonical X, index ((k * nao) + i) * nao + j, columns [0, nmo).
    std::vector<std::complex<double>> X;
    std::vector<int> nmo;
};

/// @brief Device setup descriptors. When requested, KrhfStatic omits the
/// grids, overlap ranks and matrices that the device computes.
struct KrhfGrid {
    std::vector<std::array<double, 3>> images, centers;
    std::vector<int> offsets;
    std::vector<double> alpha, coeff;
    std::array<double, 3> lengths;
    std::vector<std::array<double, 3>> positions;
    std::vector<double> charges;
    double madelung;
};

/// @brief Build the density-independent KRHF workspace (no SCF).
KrhfStatic krhf_assemble(const Frame& frame, BasisSet basis,
                         const int k_mesh[3], int charge,
                         KrhfGrid* grid = nullptr);

/// @brief Pack the same static arrays for mesh-wide unrestricted populations.
/// @param frame Orthorhombic geometry [Å].
/// @param basis Gaussian basis (s functions).
/// @param k_mesh Monkhorst–Pack divisions.
/// @param n_alpha Alpha electron count across the mesh.
/// @param n_beta Beta electron count across the mesh.
/// @param charge Cell charge [e].
/// @return Density-independent arrays. Restricted nocc is unused.
KrhfStatic kuhf_assemble(const Frame& frame, BasisSet basis,
                         const int k_mesh[3], int n_alpha, int n_beta,
                         int charge);

/// @brief One restricted k-point SCF state. The driver walks it; this type
///        does not decide convergence.
///
/// Steps follow PySCF 2.14.0 `pyscf/pbc/scf/khf.py` (`KRHF`,
/// `KSCF.get_fock`, `energy_elec`, `eig`, `make_rdm1`) and
/// `pyscf/scf/hf.py` `kernel`, with DIIS left off (`get_fock` `diis=None`).
struct KrhfCycle;
struct KrhfFilling;

/// @brief Destroy a cycle allocated by `krhf_cycle_open`.
void krhf_cycle_delete(KrhfCycle* cycle);

/// @brief Owning pointer. The deleter is a function so callers need not
///        see the cycle body.
using KrhfCycleOwner = std::unique_ptr<KrhfCycle, void (*)(KrhfCycle*)>;

/// @brief Assemble the cell and the core-Hamiltonian density guess.
/// @param frame Orthorhombic geometry [Å].
/// @param basis Gaussian basis (s functions).
/// @param k_mesh Monkhorst–Pack divisions.
/// @param charge Cell charge [e].
/// @param sigma Fermi width [Ha], zero for integer filling.
KrhfCycleOwner krhf_cycle_open(const Frame& frame, BasisSet basis,
                               const int k_mesh[3], int charge,
                               double sigma = 0);

/// Occupations used for the most recent energy trace.
const KrhfFilling& krhf_cycle_filling(const KrhfCycle& cycle);

/// Largest change in spin-summed occupations, zero for integer filling.
double krhf_cycle_residual(const KrhfCycle& cycle);

/// @brief `KSCF.get_fock` + `energy_elec` for the current density.
///        vhf = J − ½K. Stores the total energy [Hartree] including E_nn.
void krhf_cycle_fock(KrhfCycle& cycle);

/// @brief `KRHF.eig`: canonical orthogonalization then Hermitian diagonalize.
void krhf_cycle_diagonalize(KrhfCycle& cycle);

/// @brief `get_occ` + `make_rdm1` from the orbitals just diagonalized.
void krhf_cycle_density(KrhfCycle& cycle);

/// @brief Last total energy [Hartree], nuclear repulsion included.
double krhf_cycle_energy(const KrhfCycle& cycle);

/// @brief |ΔA| [Hartree] against the previous fock energy, or +∞ on the
///        first call. Records the current energy as the next baseline.
///        Does not decide convergence.
double krhf_cycle_delta(KrhfCycle& cycle);

/// @brief One unrestricted k-point SCF state. The driver walks it; this
///        type does not decide convergence.
///
/// Steps follow PySCF 2.14.0 `pyscf/pbc/scf/kuhf.py` (`KUHF.nelec`,
/// `get_veff` with `J = Ja+Jb` and `vhf = J−K`, `get_occ`, `energy_elec`,
/// `eig`), `pyscf/pbc/scf/khf.py` `KSCF.eig`, and `pyscf/scf/hf.py`
/// `kernel`, with DIIS left off (`get_fock` `diis=None`).
/// `n_alpha` and `n_beta` are mesh totals: `cell.spin = n_alpha - n_beta`
/// is not multiplied by the number of k-points.
struct KuhfCycle;

/// @brief Destroy a cycle allocated by `kuhf_cycle_open`.
void kuhf_cycle_delete(KuhfCycle* cycle);

/// @brief Owning pointer. The deleter is a function so callers need not
///        see the cycle body.
using KuhfCycleOwner = std::unique_ptr<KuhfCycle, void (*)(KuhfCycle*)>;

/// @brief Assemble the cell and the core-Hamiltonian density guess.
/// @param frame Orthorhombic geometry [Å].
/// @param basis Gaussian basis (s functions).
/// @param k_mesh Monkhorst–Pack divisions.
/// @param n_alpha α electrons across the mesh (`KUHF.nelec`).
/// @param n_beta β electrons across the mesh (`KUHF.nelec`).
/// @param charge Cell charge [e]. `n_alpha + n_beta` must equal
///        `(ΣZ)*nk − charge`.
KuhfCycleOwner kuhf_cycle_open(const Frame& frame, BasisSet basis,
                               const int k_mesh[3], int n_alpha, int n_beta,
                               int charge);

/// @brief `KUHF.get_veff` + `energy_elec` for the current spin densities.
///        J = Ja+Jb, vhf = J−K per spin. Stores the total energy
///        [Hartree] including E_nn.
void kuhf_cycle_fock(KuhfCycle& cycle);

/// @brief `KUHF.eig`: canonical orthogonalization then Hermitian
///        diagonalize, each spin (`KSCF.eig`).
void kuhf_cycle_diagonalize(KuhfCycle& cycle);

/// @brief `get_occ` (fill 1) + `make_rdm1` from the orbitals just
///        diagonalized.
void kuhf_cycle_density(KuhfCycle& cycle);

/// @brief Last total energy [Hartree], nuclear repulsion included.
double kuhf_cycle_energy(const KuhfCycle& cycle);

/// @brief Electronic trace [Ha] of the last Fock build.
double kuhf_cycle_electronic_energy(const KuhfCycle& cycle);

/// @brief Occupations [spin][k][retained orbital] of the last Fock build.
using KuhfOccupations = std::array<std::vector<std::vector<double>>, 2>;
const KuhfOccupations& kuhf_cycle_occupations(const KuhfCycle& cycle);

/// @brief |ΔE| [Hartree] against the previous fock energy, or +∞ on the
///        first call. Records the current energy as the next baseline.
///        Does not decide convergence.
double kuhf_cycle_delta(KuhfCycle& cycle);

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
