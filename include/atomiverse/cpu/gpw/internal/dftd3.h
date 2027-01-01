/// @file cpu/gpw/internal/dftd3.h
/// @brief Grimme DFT-D3 dispersion correction (zero / "original" damping) for
///        the PBE reference functional.
///
/// A self-contained additive correction (energy + analytic forces) on top of
/// the GPW DFT, evaluated as a pairwise sum over the (periodically imaged)
/// atoms. Method: Grimme, Antony, Ehrlich, Krieg, J. Chem. Phys. 132, 154104
/// (2010), zero damping:
///
///   E_disp = - Σ_{A<B} Σ_{n=6,8} s_n (C_n^AB / R_AB^n) f_{d,n}(R_AB)
///   f_{d,n}(R) = 1 / (1 + 6 (R / (s_{r,n} R0_AB))^{-α_n}), α6=14, α8=16
///   C_8^AB = 3 C_6^AB r2r4_A r2r4_B, R0_AB from the r0ab table [Bohr] C_6^AB =
///   CN-interpolated reference C6 (k3 = -4) CN_A = Σ_{B≠A}
///   1/(1+exp(-k1((rcov_A+rcov_B)/R_AB - 1))) · ½(1-tanh(R-2 rcov_AB))
///
/// Optional three-body ATM / C9 (`calculate_c9`):
///
///   C9 = −√(C6_AB C6_BC C6_CA)
///   E9 contribution folded as −s9 f_d C9 ang / (R_AB² R_BC² R_CA²)^{3/2} with
///   s9 = s6, damping_d3(rabc, r0, 4/3, 16), ang in the s1·s2·s3 form.
///
/// PBE parameters: s6 = 1.0, s8 = 0.722, sr6 = 1.217, sr8 = 1.0. A smooth
/// fifth-order cutoff zeroes each term over [rcut-1, rcut]. Periodic
/// (orthorhombic, Γ-point) lattice sums use the same image enumeration as the
/// GPW integrals. `calculate_c9` adds the three-body term; it is off
/// by default.
#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/core/dispersion/dftd3_parameters.h"
#include "atomiverse/core/dispersion/internal/d3_zero.h"

namespace ATV::cpu
{
class Box;
class Frame;
struct LaunchContext;
class NearestPairs;
} // namespace ATV::cpu

namespace ATV::cpu::gpw
{

/// @brief Result of a DFT-D3 evaluation.
struct D3Result
{
    double energy = 0.0; ///< Dispersion energy [Hartree].
    /// @brief Forces F_A = -dE/dR_A [Hartree/Bohr], one xyz triple per atom.
    std::vector<std::array<double, 3>> forces;
    /// @brief Unnormalized pair virial W_αβ [Hartree] in Voigt order
    ///        (xx,yy,zz,xy,xz,yz). Intensive stress is σ = W / V with V in
    ///        Bohr³ (or convert both energy and length to eV/Å and divide by
    ///        V_Å³). Includes lattice-image pair vectors when `periodic`.
    ///        Empty / zero when no pairs contributed. Sign: W = Σ r ⊗ F_pair
    ///        with F_pair the force on the first site of each pair term, so
    ///        σ = W/V matches σ = −(1/V) ∂E/∂ε for F = −∇E.
    double virial[6] = {0, 0, 0, 0, 0, 0};
};

/// @brief Grimme ATM storage sized at method setup.
struct AtmWorkspace
{
    // Logarithmic derivatives of sqrt(C6) multiply the whole triangle energy.
    struct AtmPair
    {
        // Molecular edges store the damping power factor, periodic pairs the image-independent radius.
        double root, damping, left, right;
    };
    struct AtmImage
    {
        int atom;
        double squared;
        std::array<double, 3> displacement;
    };

    struct Partial
    {
        D3Result result;
        std::vector<double> cn;
    };
    std::vector<AtmPair> pairs;
    std::vector<std::vector<AtmImage>> images;
    std::vector<Partial> partials;
    /// @brief Reserve forward images and reduction buffers.
    /// @param n Atom count. @param cell Face heights [Bohr], null for molecules.
    /// @param cutoff Maximum triangle edge [Bohr].
    void resize(int n, const double* cell, double cutoff = 40.);
    /// @brief Add triangles through the squared edge cutoff [Bohr²] and optionally their derivatives.
    /// @param box Lattice [Å] for edges joining two images of one atom in a neighbor list.
    void accumulate(double cutoff2, D3Result& result, std::vector<double>& adjoint, bool gradients,
                    const Box* box = nullptr);
};

/// @brief Grimme D3(BJ) over a full periodic neighbor list.
class D3PeriodicWorkspace
{
  public:
    /// @brief Allocate per-atom storage before evaluating a geometry.
    void resize(int n);
    /// @brief Use explicit images in Å and owned atomic numbers. Cutoff and a2 are in Bohr.
    /// @return Energy, forces and strain virial in atomic units, valid until the next call.
    const D3Result& evaluate(const LaunchContext& ctx, std::span<const int> species, const dispersion::D3Params& params,
                             double cutoff, double s6, double s8, double a1, double a2, AtmWorkspace* atm,
                             bool gradients);

  private:
    D3Result result;
    std::vector<std::array<double, 7>> weight, derivative;
    std::vector<double> dedcn;
};

/// @brief Largest atomic number of the complete reference set.
inline constexpr int kD3MolecularMaxElem = 103;

/// @brief Geometry-independent molecular D3(BJ) reference data.
///
/// Covers Z = 1..103 with the complete CN-resolved C6 reference set, unlike the
/// subset in `D3Params` that the periodic GPW / plane-wave / tight-binding
/// consumers keep.
struct D3MolecularReference
{
    /// @brief k2-folded covalent radii [Bohr], indexed by Z (index 0 unused).
    std::array<double, kD3MolecularMaxElem + 1> rcov{};
    /// @brief Processed r2r4 [a.u.], sqrt(0.5*r4r2*sqrt(Z)), indexed by Z.
    std::array<double, kD3MolecularMaxElem + 1> r2r4{};
    /// @brief Number of CN reference states per element.
    std::array<int, kD3MolecularMaxElem + 1> reference_count{};
    /// @brief Reference coordination numbers per element (unused slots -1).
    std::array<std::array<double, 7>, kD3MolecularMaxElem + 1> reference_cn{};
    /// @brief Reference C6 [Hartree*Bohr^6] for element pair (za, zb) and
    ///        references (i, j), stored at `c6[za][zb][7 * i + j]`.
    std::vector<std::array<std::array<double, 49>, kD3MolecularMaxElem + 1>> c6;

    /// @brief Build the reference set from the in-tree generated tables.
    /// @throws std::runtime_error on a nonfinite or negative coefficient.
    D3MolecularReference();
};

/// @brief Shared immutable molecular reference (initialized on first use,
///        outside any mounted launch).
/// @return The process-wide molecular D3 reference set.
const D3MolecularReference& d3_molecular_reference();

/// @brief Molecular zero damping, indexed by ordered elemental Z.
struct D3ZeroDamping
{
    std::vector<std::array<dispersion::internal::D3ZeroPair, kD3MolecularMaxElem + 1>> pairs;
    D3ZeroDamping(double rs6, double rs8);
};

/// @brief Element-pair factors for rational damping, in atomic units.
class D3BJPair
{
  public:
    D3BJPair(double q, double a1, double a2);
    [[nodiscard]] dispersion::internal::D3ZeroPair::Radial radial(double r2, double s6, double s8) const;

  private:
    double q_;
    double sixth_;
    double eighth_;
};

/// @brief Reusable molecular D3 workspace; setup resizes once.
///
/// Rational damping with the complete reference set. The periodic model in
/// `dftd3_pbe` / `dftd3_pbe_bj` keeps its distinct CN and radius conventions.
///
/// The atoms stand in open space. Mounted ATM uses the registered half list.
/// Without a covering list, isolated two-body and standalone evaluations
/// use a half list of overlapping intervals along the molecule's longest axis.
struct D3MolecularWorkspace
{
    D3MolecularWorkspace();
    ~D3MolecularWorkspace();
    /// The copy finds its own neighbors.
    D3MolecularWorkspace(const D3MolecularWorkspace& other);
    D3MolecularWorkspace(D3MolecularWorkspace&&) noexcept;
    D3MolecularWorkspace& operator=(const D3MolecularWorkspace&) = delete;
    D3MolecularWorkspace& operator=(D3MolecularWorkspace&&) = delete;

    std::vector<int> z;                            ///< Elemental Z per atom.
    std::vector<std::array<double, 3>> pos;        ///< Positions [Bohr].
    std::vector<double> cn;                        ///< Coordination numbers.
    std::vector<double> dedcn;                     ///< dE/dCN [Hartree].
    std::vector<std::array<double, 7>> weight;     ///< Reference weights.
    std::vector<std::array<double, 7>> derivative; ///< dWeight/dCN.

    /// @brief Size every per-atom buffer for `n` atoms.
    /// @param n Atom count.
    /// @param s9 Dimensionless ATM scale, zero to omit triple storage.
    void resize(std::size_t n, double s9 = 0);
    /// @brief Read elemental Z and coordinates into the prepared buffers.
    /// @param frame Molecular geometry in run length units.
    /// @param to_bohr Bohr per run length unit.
    /// @param unwrap Restore the image offsets of mounted atoms.
    void read_frame(const Frame& frame, double to_bohr, bool unwrap);
    /// @brief BJ pair sum [Hartree] for precomputed z and cn and a half list [Å].
    [[nodiscard]] double bj_energy(const NearestPairs& pairs, std::span<const D3BJPair> damping, double s6, double s8,
                                   double to_bohr);
    /// @brief Molecular D3 energy and forces for the stored geometry.
    /// @param ref Molecular reference set.
    /// @param s6 C6 scale. @param s8 C8 scale. @param a1 BJ scale.
    /// @param a2 BJ offset [Bohr].
    /// @param cn_cutoff Coordination-number cutoff [Bohr].
    /// @param pair_cutoff Two-body cutoff [Bohr].
    /// @param energy Output energy [Hartree].
    /// @param forces Output forces [Hartree/Bohr], presized by the caller.
    /// @param zero Select zero damping instead of BJ (a1 and a2 unused).
    /// @param width Smooth pair cutoff width [Bohr], zero for a hard cutoff.
    /// @param mounted Parent providing the half list for mounted ATM.
    /// @param to_bohr Bohr per run length unit.
    void evaluate(const D3MolecularReference& ref, double s6, double s8, double a1, double a2, double cn_cutoff,
                  double pair_cutoff, double& energy, std::vector<std::array<double, 3>>& forces,
                  const D3ZeroDamping* zero = nullptr, double width = 0, const LaunchContext* mounted = nullptr,
                  double to_bohr = 1);

    double s9_ = 0;
    AtmWorkspace atm_;
    struct Neighbors;
    std::unique_ptr<Neighbors> neighbors_;
};

/// @brief PBE-D3 (zero damping) dispersion energy and forces.
///
/// @param Z        Atomic numbers, length N (1-based element identity).
/// @param pos_bohr Atom positions [Bohr], length N.
/// @param cell_bohr Orthorhombic box lengths a,b,c [Bohr] (used iff periodic).
/// @param periodic When true, sum over lattice images within `rcut_bohr`; when
///        false, a single isolated cluster (no images).
/// @param params   D3 reference parameters (`D3Params{}`, in-tree tables).
/// @param rcut_bohr Pair / ABC cutoff [Bohr], the full pair distance.
/// @param calculate_c9 Include three-body ATM / C9.
/// @return Energy [Hartree] and forces [Hartree/Bohr].
D3Result dftd3_pbe(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                   const double cell_bohr[3], bool periodic, const dispersion::D3Params& params,
                   double rcut_bohr = 40.0, bool calculate_c9 = false);

/// @brief PBE-D3 with Becke–Johnson (rational) damping.
///
///   E = −Σ_{A<B} [ s6 C6/(R⁶ + f⁶) + s8 C8/(R⁸ + f⁸) ]
///   f  = a1 √(C8/C6) + a2
///
/// PBE-D3(BJ) defaults (Grimme et al., J. Comput. Chem. 32, 1456 (2011)):
/// s6 = 1.0, s8 = 0.7875, a1 = 0.4289, a2 = 4.4407 Bohr.
///
/// Coordination numbers: when `tanh_cn` is false (default), use the original
/// Grimme form. When true, use the form with an extra long-range tanh factor,
/// which periodic GPW uses.
///
/// @param Z         Atomic numbers, length N.
/// @param pos_bohr  Atom positions [Bohr], length N.
/// @param cell_bohr Orthorhombic box lengths a,b,c [Bohr] (used iff periodic).
/// @param periodic  Lattice images within `rcut_bohr` when true; isolated else.
/// @param params    D3 reference parameters (`D3Params{}`).
/// @param rcut_bohr Pair cutoff [Bohr] (default 94.2 ≈ 50 Å).
/// @param s6        C6 scale (default 1.0 for PBE).
/// @param s8        C8 scale (default 0.7875 for PBE-BJ).
/// @param a1        BJ steepness (default 0.4289 for PBE).
/// @param a2        BJ offset [Bohr] (default 4.4407 for PBE).
/// @param tanh_cn Use the coordination-number form with the long-range tanh
/// factor.
/// @param calculate_c9 Include ATM with s9 = s6 for the tanh form or s9 = 1 and
///        a 40 Bohr cap on coordination and triple edges for Grimme CN.
/// @param workspace Prepared Grimme ATM storage for mounted calculations.
/// @param energy_only Allow omission of derivatives when only energy is read.
/// @return Energy [Hartree] and forces [Hartree/Bohr].
D3Result dftd3_pbe_bj(const std::vector<int>& Z, const std::vector<std::array<double, 3>>& pos_bohr,
                      const double cell_bohr[3], bool periodic, const dispersion::D3Params& params,
                      double rcut_bohr = 94.2, double s6 = 1.0, double s8 = 0.7875, double a1 = 0.4289,
                      double a2 = 4.4407, bool tanh_cn = false, bool calculate_c9 = false,
                      AtmWorkspace* workspace = nullptr, bool energy_only = false);

} // namespace ATV::cpu::gpw
