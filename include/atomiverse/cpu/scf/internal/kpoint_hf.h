/// @file cpu/scf/internal/kpoint_hf.h
/// @brief Periodic k-point restricted Hartree–Fock (FFT density fitting).
///
/// Coulomb and exchange come from densities on an FFT mesh, with the Ewald
///   correction of the exchange divergence. RHF uses vhf = J − ½K; UHF uses J =
///   Ja+Jb and vhf = J−K per spin. The full mesh may be shifted or Γ-centered.
///
/// All-electron s and p functions on a periodic cell; l > 1 throws. KUHF uses the same FFT J/K; only the
/// spin assembly differs. The iteration lives on `cpu::scf::KUHF` (`Driver<scf::Phase>`), not here.
#pragma once

#include "atomiverse/cpu/scf/gradient_result.h"
#include <array>
#include <complex>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::scf::internal
{

/// @brief One primitive: contraction coefficient (radial norm included) and l.
struct PgtoSpec
{
    int l = 0;
    double alpha = 0.0;
    double c_scaled = 0.0;
};

/// @brief FFT mesh for an orthorhombic cell. The kinetic cutoff is estimated
///        from `precision` (default 1e-8).
/// @param L_bohr     Orthorhombic edges [Bohr].
/// @param prims      Primitives (steepest sets the cutoff).
/// @param nprim      Count.
/// @param precision  Integral target (dimensionless threshold).
/// @return Odd mesh {nx,ny,nz}.
std::array<int, 3> fft_mesh_orthorhombic(const double L_bohr[3], const PgtoSpec* prims, int nprim, double precision);

/// @brief Real-space lattice cutoff [Bohr] from the most diffuse primitive
///        (overlap + kinetic penalty).
double lattice_rcut(const PgtoSpec* prims, int nprim, double precision);

/// @brief Ewald nuclear repulsion [Hartree] for a 3D cell (Martin
///        App. F2, as corrected there).
/// @param Z       Nuclear charges [e], length `natm`.
/// @param R       Positions [Bohr], `R[a][3]`.
/// @param natm    Atom count.
/// @param box  Lattice columns [Bohr].
/// @param precision Relative cutoff.
/// @param gradient Optional additive energy gradient [Ha/Bohr], xyz per atom.
/// @param strain Optional additive strain derivative [Ha].
double ewald_nuclear(const double* Z, const double (*R)[3], int natm, const Box& box, double precision,
                     std::span<double> gradient = {}, std::array<double, 6>* strain = nullptr);

/// @brief Check positive odd dimensions and return the representable grid size.
int fft_grid_size(std::array<int, 3> mesh);

/// @brief Refuse a mesh that the exchange cannot use.
///
/// The exchange sums over all pairs of points, and its Ewald correction is
/// that of the crystal cell repeated by the mesh. Both need every point.
/// @param mesh Mesh given by the user.
/// @param owner Class named in the message.
/// @param fft_mesh Fixed or computed FFT dimensions, if known.
/// @return Checked grid size, or its lower bound of one until the grid is known.
/// @throws std::invalid_argument for folded, invalid or unindexable meshes.
int require_full_mesh(const ATV::electronic::MonkhorstPack& mesh, const char* owner,
                      std::optional<std::array<int, 3>> fft_mesh = {});

/// @brief In-place 3D FFT, NumPy `fftn` / `ifftn` normalization and
///        C-order index `iz + nz*(iy + ny*ix)`.
class KpointFft
{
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
    void transform(std::span<std::complex<double>> input, std::span<std::complex<double>> output, bool inverse) const;

  private:
    std::array<int, 3> mesh_;
    std::vector<std::complex<double>> scratch_;
    std::vector<std::complex<double>> phase_[3][2];
};

/// @brief Density-independent k-point HF quantities (geometry, basis, Hcore, AO).
///        The SCF step consumes these; it does not rebuild them.
struct KrhfStatic
{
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
struct KrhfGrid
{
    std::vector<std::array<double, 3>> images, centers;
    std::vector<int> offsets;
    std::vector<double> alpha, coeff;
    std::array<double, 3> lengths{};
    std::vector<std::array<double, 3>> positions;
    std::vector<double> charges;
    double madelung = 0;
};

/// @brief Build the density-independent KRHF workspace (no SCF).
KrhfStatic krhf_assemble(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points, int charge,
                         KrhfGrid* grid = nullptr);

/// @brief Pack the same static arrays for mesh-wide unrestricted populations.
/// @param frame Orthorhombic geometry [Å].
/// @param basis Gaussian basis (s functions).
/// @param k_points Full mesh (`require_full_mesh`).
/// @param n_alpha Alpha electron count across the mesh.
/// @param n_beta Beta electron count across the mesh.
/// @param charge Cell charge [e].
/// @return Density-independent arrays. Restricted nocc is unused.
KrhfStatic kuhf_assemble(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points,
                         int n_alpha, int n_beta, int charge);

enum class KpointDerivative
{
    None,
    Forces,
    Stress
};

/// @brief One restricted k-point SCF state. The driver walks it; this type
///        does not decide convergence.
///
/// DIIS is off.
struct KrhfCycle;
struct KrhfFilling;

/// @brief Destroy a cycle allocated by `krhf_cycle_open`.
void krhf_cycle_delete(KrhfCycle* cycle);

/// @brief Owning pointer. The deleter is a function so callers need not
///        see the cycle body.
using KrhfCycleOwner = std::unique_ptr<KrhfCycle, void (*)(KrhfCycle*)>;

/// @brief Assemble the cell and the initial density from the core Hamiltonian or supplied Fock matrices.
/// @param frame Periodic geometry [Å].
/// @param basis Gaussian basis (s and p functions for CPU cycles).
/// @param k_points Full mesh (`require_full_mesh`).
/// @param charge Cell charge [e].
/// @param sigma Fermi width [Ha], zero for integer filling.
/// @param mesh Optional fixed quadrature dimensions.
/// @param derivative Retain the evaluated state for the requested derivative.
/// @param initial_fock Optional Hermitian AO matrices [Ha], ordered by spin, k point, row and column.
KrhfCycleOwner krhf_cycle_open(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points,
                               int charge, double sigma = 0, std::optional<std::array<int, 3>> mesh = {},
                               KpointDerivative derivative = KpointDerivative::None,
                               std::span<const std::complex<double>> initial_fock = {});

/// Occupations used for the most recent energy trace.
const KrhfFilling& krhf_cycle_filling(const KrhfCycle& cycle);

/// Occupation change for smearing, orbital gradient norm for integer filling.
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
/// `J = Ja+Jb` and `vhf = J−K` per spin; DIIS is off. `n_alpha` and `n_beta`
/// are mesh totals: the spin `n_alpha - n_beta` is not multiplied by the number
/// of k-points.
struct KuhfCycle;

/// @brief Destroy a cycle allocated by `kuhf_cycle_open`.
void kuhf_cycle_delete(KuhfCycle* cycle);

/// @brief Owning pointer. The deleter is a function so callers need not
///        see the cycle body.
using KuhfCycleOwner = std::unique_ptr<KuhfCycle, void (*)(KuhfCycle*)>;

/// @brief Assemble the cell and the initial density from the core Hamiltonian or supplied Fock matrices.
/// @param frame Periodic geometry [Å].
/// @param basis Gaussian basis (s and p functions for CPU cycles).
/// @param k_points Full mesh (`require_full_mesh`).
/// @param n_alpha α electrons across the mesh (`KUHF.nelec`).
/// @param n_beta β electrons across the mesh (`KUHF.nelec`).
/// @param charge Cell charge [e]. `n_alpha + n_beta` must equal
///        `(ΣZ)*nk − charge`.
/// @param mesh Optional fixed quadrature dimensions.
/// @param derivative Retain the evaluated state for the requested derivative.
/// @param initial_fock Optional Hermitian AO matrices [Ha], ordered by spin, k point, row and column.
KuhfCycleOwner kuhf_cycle_open(const Frame& frame, BasisSet basis, const ATV::electronic::MonkhorstPack& k_points,
                               int n_alpha, int n_beta, int charge, std::optional<std::array<int, 3>> mesh = {},
                               KpointDerivative derivative = KpointDerivative::None,
                               std::span<const std::complex<double>> initial_fock = {});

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

/// @brief |ΔE| [Hartree] against the previous fock energy, or +∞ on the
///        first call. Records the current energy as the next baseline.
///        Does not decide convergence.
double kuhf_cycle_delta(KuhfCycle& cycle);
/// @brief Combined orbital gradient norm for both spins.
double kuhf_cycle_residual(const KuhfCycle& cycle);
/// @brief Analytic nuclear forces of the evaluated restricted density.
GradientResult krhf_cycle_forces(KrhfCycle& cycle);
/// @brief Analytic nuclear forces of the evaluated unrestricted densities.
GradientResult kuhf_cycle_forces(KuhfCycle& cycle);
/// @brief Publish the extensive negative strain derivative [eV].
void publish_kpoint_stress(Frame& frame, KrhfCycle& cycle);
void publish_kpoint_stress(Frame& frame, KuhfCycle& cycle);
/// @brief Convert the extensive virial to pressure in the Frame style.
std::array<double, 6> kpoint_pressure(const Frame& frame);
/// @brief Publish the force contribution in electronic units.
void publish_kpoint_forces(Frame& frame, const GradientResult& result, bool accumulate);

} // namespace ATV::cpu::scf::internal
