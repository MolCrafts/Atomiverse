/// @file cpu/gpw/internal/gpw_atom.h
/// @brief Engine-private per-atom GPW payload and the `GpwDft` atom-level door.
///
/// `GpwAtom` is the flattened (basis-on-centre + core) form every GPW kernel
/// consumes. It is **not** public currency: the public surface is
/// `GpwDft::calc_energy(Frame&)` / `calc_forces(Frame&)`, and the method derives these
/// from the Frame (Å → Bohr, Z → `GpwDft::kinds()`). Engine code that must
/// drive the solver at a hand-built geometry (the `GPWEvaluator` AIMD
/// branches, strained-cell stress samples, FD oracles, CUDA product shell)
/// goes through `GpwDftAccess`.
#pragma once

#include <array>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::gpw
{

class GpwDft;
class GpwParameters;
struct GpwResult;

namespace internal
{

struct GpwGeometry;
struct GpwWorkspace;

/// @brief One atom's GPW data: electronic charge, basis, and core parameters.
struct GpwAtom
{
    double z_val = 0.0;                   ///< valence charge (electrons it contributes).
    int z = 0;                            ///< atomic number Z (for DFT-D3; 0 = unset).
    double pos[3] = {0, 0, 0};            ///< position [Bohr].
    std::vector<GridBasisFunction> basis; ///< contracted GTOs, already centered at pos.
    /// @brief Angular momentum ℓ of each entry in `basis` (same length; for DFT+U).
    std::vector<int> basis_l;
    double rloc = 0.0;                        ///< Gaussian nuclear width or GTH local radius [bohr].
    std::vector<double> cloc;                 ///< GTH local short-range C coefficients.
    std::vector<GthNonlocalChannel> nonlocal; ///< GTH nonlocal projector channels.

    GpwAtom() = default;

    /// @brief Construct from a contracted basis + GTH potential.
    ///
    /// Converts each contracted shell of `basis` into Cartesian
    /// GridBasisFunctions centered at `pos`, folding the per-primitive Gaussian
    /// normalization N(alpha,L) = (2 alpha/pi)^{3/4} (4 alpha)^{L/2} into the
    /// coefficient (the L alpha-power fixes the spanned space; the constant
    /// factor is irrelevant to the energy). Angular functions are the (2L+1)
    /// pure-spherical real solid harmonics from real_solid_harmonics(L), for
    /// any L.
    /// @param position      Atom position [Bohr]; z_val is taken from `pot.zion`.
    /// @param orbitals      Contracted Gaussian basis to center at `position`.
    /// @param pot           GTH pseudopotential (local + nonlocal channels).
    /// @param atomic_number Atomic number Z (needed only for DFT-D3, `ATV::gpw::D3`).
    GpwAtom(const double position[3], const GaussianBasis& orbitals, const GthPotential& pot, int atomic_number = 0);

    /// @brief Neutral all-electron center with DZVP-ALL orbitals and ALL nuclear width.
    /// @param position Atom position [bohr].
    /// @param species Nuclear species, which sets the electron count.
    GpwAtom(const double position[3], molrs::Element species);

  private:
    void expand_basis(const GaussianBasis& orbitals);
};

/// @brief GPW cell [Bohr] from a Frame box [Å].
///
/// GPW carries the cell as three edge lengths and builds its lattice images
/// from them, so a sheared box would be solved on `diag(h)` — a different
/// Bravais lattice, wrong at O(shear). It is refused, not approximated.
/// @param box Frame cell [Å].
/// @return Orthorhombic edge lengths [Bohr].
/// @throws std::invalid_argument when `box` has a non-zero off-diagonal.
std::array<double, 3> cell_from_box(const Box& box);

/// @brief Refuse an unconverged SCF where a parent loop would use it.
/// @param result Result of the last run.
/// @param max_iter Iteration cap of that run, for the message.
/// @throws std::runtime_error when `result.converged` is false.
void require_converged(const GpwResult& result, int max_iter);

/// @brief Refuse independent replicas: the k-point collectives of a method run
///        on every rank of the job.
/// @param context Context of the launch.
/// @throws std::runtime_error for a serial replica under several ranks.
void refuse_serial_replicas(const Context& context);

/// @brief Add the total energy to `kEnergy` and `kEnergyElectronic` [eV].
/// @param frame Frame to write; the hosting phase zeroes it.
/// @param result Result of the last solve.
void add_energy_to_frame(Frame& frame, const GpwResult& result);

/// @brief Add forces to the frame's `kAtom_f*` [eV/Å].
/// @param frame Frame to write; the hosting phase zeroes it.
/// @param forces One force per local atom [Hartree/Bohr].
void add_forces_to_frame(Frame& frame, const std::vector<std::array<double, 3>>& forces);

/// @brief Add a stress to the frame's `kStress`, the extensive virial W = σΩ [eV]
///        that evaluators accumulate and ranks sum.
/// @param frame Frame to write; the hosting phase zeroes it.
/// @param sigma Intensive Voigt stress σ = −(1/Ω)∂E/∂ε [Hartree/Bohr³].
void add_stress_to_frame(Frame& frame, const std::array<double, 6>& sigma);

/// @brief Atom-level door into `GpwDft` for engine-internal callers.
///
/// Every public entry of `GpwDft` takes a `Frame`; these static members
/// reach the private atom-level bodies the Frame entries forward to. Only
/// engine code (GPW internals, `GPWEvaluator`, the CUDA product shell and
/// unit tests of internal kernels) may call them.
struct GpwDftAccess
{
    /// @brief Disqualify the previous SCF before validating a new frame.
    /// @param m Method whose reference must converge again.
    static void invalidate_reference(GpwDft& m);

    /// @brief Replace the SCF iteration cap without the checks of the setter.
    /// @return The previous cap.
    static int exchange_max_iter(GpwDft& m, int max_iter) noexcept;

    /// @brief Replace the k points and keep the last result as a reference.
    /// @return The previous k points.
    static std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList> exchange_k_points(
        GpwDft& m, std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList> sampling);

    /// @brief Refuse a method whose occupation is not known yet.
    /// @param caller Name for the message.
    /// @throws std::logic_error before `build(frame)`.
    static void require_built(const GpwDft& m, const char* caller);

    /// @brief Set the orthorhombic cell the next build/run solves in.
    /// @param m Method to update.
    /// @param cell_bohr Box edge lengths [Bohr].
    static void set_cell(GpwDft& m, const std::array<double, 3>& cell_bohr);

    /// @brief Fail-fast configuration check against an atom set (cell must
    ///        already be set).
    /// @param m Method to validate.
    /// @param reference Atoms at the reference geometry [Bohr].
    static void build(GpwDft& m, const std::vector<GpwAtom>& reference);

    /// @brief Atom-level SCF with optional warm starts (see `GpwDft` docs of
    ///        each guess on the private body).
    /// @param m Built method.
    /// @param atoms Geometry [Bohr].
    /// @param guess_C Optional warm-start MO coefficients.
    /// @param guess_P Optional initial density (RKS total / UKS α).
    /// @param guess_P_beta Optional UKS β initial density.
    /// @param guess_P_k Optional multi-k initial densities (RKS / UKS α).
    /// @param guess_P_k_beta Optional multi-k UKS β initial densities.
    /// @return The method's owned result (valid until the next run).
    static GpwResult& run(GpwDft& m, const std::vector<GpwAtom>& atoms, const linalg::RealMatrix* guess_C = nullptr,
                          const linalg::RealMatrix* guess_P = nullptr, const linalg::RealMatrix* guess_P_beta = nullptr,
                          const std::vector<linalg::CplxMatrix>* guess_P_k = nullptr,
                          const std::vector<linalg::CplxMatrix>* guess_P_k_beta = nullptr);

    /// @brief Γ overlap S at `atoms` (basis assembly only).
    /// @param m Built method (Γ path).
    /// @param atoms Geometry [Bohr].
    /// @return S [nb × nb], dimensionless.
    static linalg::RealMatrix overlap(const GpwDft& m, const std::vector<GpwAtom>& atoms);

    /// @brief Multi-k Bloch overlaps S_k at `atoms`.
    /// @param m Built method (k path).
    /// @param atoms Geometry [Bohr].
    /// @return One S_k [nb × nb] per sampled k.
    static std::vector<linalg::CplxMatrix> overlap_k(const GpwDft& m, const std::vector<GpwAtom>& atoms);

    /// @brief Unbuilt copy of every parameter, the kinds and the cell.
    /// @param m Source method.
    /// @return Fresh method; call `build` before `run`.
    static GpwDft clone(const GpwDft& m);

    /// @brief Unbuilt CPU method with the parameters of either backend.
    /// @param parameters Copied in full, with the derived occupation.
    /// @param cell_bohr Box edge lengths [Bohr].
    /// @return Fresh method.
    static GpwDft with_parameters(const GpwParameters& parameters, const std::array<double, 3>& cell_bohr);

    /// @brief Assemble the atom set at the Frame's geometry (Å → Bohr) from
    ///        `m.kinds()` (Z in `kAtom_atomic_number`).
    /// @param m Method owning the kinds.
    /// @param frame Geometry [Å] + Z.
    /// @return One `GpwAtom` per local atom.
    /// @throws std::invalid_argument when a Z has no configured `Kind`.
    static std::vector<GpwAtom> atoms_from_frame(const GpwParameters& m, const Frame& frame);

    /// @brief Read-only operators and potentials from the most recent run.
    static const GpwGeometry& geometry(const GpwDft& m);
    static const GpwWorkspace& workspace(const GpwDft& m);
};

} // namespace internal
} // namespace ATV::cpu::gpw
