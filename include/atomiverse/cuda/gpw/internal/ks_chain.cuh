/// @file cuda/gpw/internal/ks_chain.cuh
/// @brief Composed Γ-point device KS stage: products → ρ → Poisson → XC → V_eff → integrate.
///
/// Stage unit reusing landed footholds (`product_collocate`, `PoissonFftDevice`,
/// Padé LDA/LSD and restricted/collinear PBE-family GGA (PBE/PBEsol/RevPBE/RPBE) via
/// spectral spin gradients/flux divergences and shared device XC point laws,
/// `product_integrate`, spectral multigrid prolong/restrict). Mirrors the
/// fine-grid paths of CPU `ks_grid_build_rks/uks` (Padé or PBE-family GGA,
/// periodic Poisson) plus collocate/integrate bookends, and the multi-level
/// product density assembly of CPU Γ multigrid (collocate per level → spectral
/// prolong to fine → KS on fine → spectral restrict → integrate per level).
/// **Not** a full GPW method product: no k-points, no vdW, no public
/// `GpwDft` surface. Collinear UKS is an optional stage API (`run_uks`)
/// composed under the product. Full CUDA GPW product public shape is frozen
/// to equal CPU `GpwDft`; this
/// stage unit is never promoted to user API.
#pragma once

#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/gpw/internal/multigrid_transfer.cuh"
#include "atomiverse/cuda/gpw/internal/poisson_fft.cuh"
#include "atomiverse/cuda/gpw/internal/product_collocate.cuh"
#include "atomiverse/cuda/gpw/internal/product_integrate.cuh"
#include "atomiverse/cuda/gpw/internal/spectral_fft.cuh"
#include "atomiverse/cuda/xc/xc_pade.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <memory>
#include <vector>

namespace ATV {
namespace cuda {
namespace gpw {
namespace internal {

/// @brief Host-side scalars from one KS-chain launch [Hartree].
struct KsChainEnergies {
    double e_hartree = 0.0; ///< 0.5 w Σ n V_es (Poisson of n = ρ − n_ion).
    double e_xc = 0.0;      ///< w Σ ρ ε_xc (Padé LDA or PBE-family GGA).
    double e_locgrid = 0.0; ///< w Σ ρ V_loc when V_loc provided; else 0.
};

/// @brief Borrowed FP64 device energies [Ha], valid until the next KS build.
struct KsEnergyView {
    const double* hartree;
    const double* xc;
    const double* local; ///< Null when there is no local grid potential.
    cudaStream_t stream;

    /// @brief Synchronize and retrieve the energy pieces at a host boundary.
    /// @return Electrostatic, XC and local grid contributions [Ha].
    KsChainEnergies download() const;
};

/// @brief Device-resident restricted/collinear KS chain for one orthorhombic grid shape.
///
/// Owns workspace + a `PoissonFftDevice` + a `SpectralFftDevice` (GGA). Caller
/// owns product arrays and optional ion / local-PP grids. All scientific work
/// stays on device after products (and optional n_ion / V_loc) are already on
/// device.
class KsChainDevice {
    struct CompactSpin;
    std::unique_ptr<CompactSpin> compact_;
    CollocateGridDesc coll_grid_{};
    GpwGridDesc poisson_grid_{};
    long ntot_ = 0;
    double weight_ = 0.0;
    cudaStream_t stream_ = nullptr;

    PoissonFftDevice poisson_;
    SpectralFftDevice spectral_;

    double* d_rho_ = nullptr;   ///< electron density ρ (total; UKS: ρ_α+ρ_β)
    double* d_n_tot_ = nullptr; ///< n = ρ − n_ion (Poisson input)
    double* d_v_es_ = nullptr;  ///< electrostatic potential
    double* d_vxc_ = nullptr;   ///< XC potential (RKS; UKS: V_xc^α)
    double* d_exc_ = nullptr;   ///< per-electron ε_xc
    double* d_veff_ = nullptr;  ///< V_es + V_xc [+ V_loc] (RKS; UKS: V_eff^α)
    double* d_e_xc_ = nullptr;  ///< XC partials, result at index 0
    double* d_e_loc_ = nullptr; ///< local partials, result at index 0
    // GGA scratch: ∇ρ / flux components + divergence of flux.
    double* d_gx_ = nullptr;
    double* d_gy_ = nullptr;
    double* d_gz_ = nullptr;
    double* d_div_ = nullptr;
    // Collinear UKS workspace (allocated by prepare_uks).
    double* d_rho_a_ = nullptr;
    double* d_rho_b_ = nullptr;
    double* d_vxc_b_ = nullptr;
    double* d_veff_b_ = nullptr;
    // Beta gradient/flux fields. Alpha reuses d_g{x,y,z}; div is sequential.
    double* d_gbx_ = nullptr;
    double* d_gby_ = nullptr;
    double* d_gbz_ = nullptr;

  public:
    /// @brief Allocate workspace + Poisson / spectral plans for grid shape / cell.
    /// @param coll   Orthorhombic collocate grid (n, L, origin) [Bohr].
    /// @param stream CUDA stream (default stream if null).
    explicit KsChainDevice(const CollocateGridDesc& coll,
                           cudaStream_t stream = nullptr);
    ~KsChainDevice();

    KsChainDevice(const KsChainDevice&) = delete;
    KsChainDevice& operator=(const KsChainDevice&) = delete;

    /// @brief Run the full chain on device.
    ///
    /// Steps (all device):
    ///  1. zero ρ; collocate products → ρ
    ///  2. n = ρ − n_ion (n_ion null ⇒ n = ρ)
    ///  3. Poisson(n) → V_es, e_hartree
    ///  4. XC(ρ) → V_xc, ε_xc; E_xc = w Σ ρ ε_xc
    ///     - PADE: Padé LDA on total ρ
    ///     - PBE family: spectral ∇ρ → selected GGA (local v_ρ, flux) →
    ///             spectral −∇·flux → V_xc = v_ρ − div
    ///  5. V_eff = V_es + V_xc [+ V_loc]; optional e_locgrid = w Σ ρ V_loc
    ///  6. if d_acc: integrate V_eff against product shapes → d_acc[0..nprod)
    ///
    /// @param d_prods Device products, length nprod (collocate uses weight;
    ///                integrate is shape-only).
    /// @param nprod   Number of products (≥ 1 for a meaningful density).
    /// @param d_n_ion Optional ionic Gaussian density, length npts (null ⇒ 0).
    /// @param d_v_loc Optional short-range local PP, length npts (null ⇒ 0).
    /// @param d_acc   Optional per-product integrate output, length nprod
    ///                (null ⇒ skip integrate).
    /// @param xc      `PADE` default or PBE/PBEsol/RevPBE/RPBE
    ///                (PBE-family kernels require `ATV_HAS_PW`).
    /// @return Device energy view on the chain stream.
    KsEnergyView run(const DeviceProduct* d_prods, int nprod,
                     const double* d_n_ion = nullptr,
                     const double* d_v_loc = nullptr, double* d_acc = nullptr,
                     cpu::xc::XCType xc = cpu::xc::XCType::PADE);

    /// @brief Run Poisson+XC+assemble from a pre-built fine-grid density.
    ///
    /// Skips product collocate. Copies `d_rho_in` into internal ρ, then steps
    /// 2–5 of `run`. Optional integrate against `d_prods` on this (fine) grid
    /// only — multigrid integrate-on-coarse is `KsMultiGridChainDevice`.
    ///
    /// @param d_rho_in Device density, length npts (not modified).
    /// @param d_n_ion  Optional ionic density on the same grid.
    /// @param d_v_loc  Optional local PP on the same grid.
    /// @param d_prods  Optional products for fine-grid integrate (null + nprod
    ///                 0 ⇒ skip integrate).
    /// @param nprod    Number of products for optional integrate.
    /// @param d_acc    Optional integrate output (null ⇒ skip).
    /// @param xc       PADE or PBE/PBEsol/RevPBE/RPBE, as in `run`.
    KsEnergyView run_from_rho(const double* d_rho_in,
                              const double* d_n_ion = nullptr,
                              const double* d_v_loc = nullptr,
                              const DeviceProduct* d_prods = nullptr,
                              int nprod = 0, double* d_acc = nullptr,
                              cpu::xc::XCType xc = cpu::xc::XCType::PADE);

    /// @brief Reserve spin fields before run_uks or run_uks_from_rho.
    /// @param xc Functional determining whether beta gradient fields are needed.
    void prepare_uks(cpu::xc::XCType xc);

    /// @brief Collinear UKS product chain (Padé LSD or pure PBE-family GGA).
    ///
    /// Steps (all device):
    ///  1. collocate α products → ρ_α; collocate β products → ρ_β
    ///     (nprod_σ==0 ⇒ that spin density is zero)
    ///  2. ρ = ρ_α + ρ_β; n = ρ − n_ion
    ///  3. Poisson(n) → V_es, e_hartree
    ///  4. Spin XC(ρ_α, ρ_β) → V_xc^α/β, E_xc; GGA includes both
    ///     spectral gradients and flux divergences before integration.
    ///  5. V_eff^σ = V_es + V_xc^σ [+ V_loc]; e_locgrid = w Σ ρ V_loc
    ///  6. optional integrate V_eff^σ against product shapes → d_acc_σ
    ///
    /// @param d_prods_a α products (null only if nprod_a==0).
    /// @param nprod_a   α product count (≥ 0).
    /// @param d_prods_b β products (null only if nprod_b==0).
    /// @param nprod_b   β product count (≥ 0).
    /// @param d_n_ion   Optional ionic density.
    /// @param d_v_loc   Optional local PP.
    /// @param d_acc_a   Optional α integrate output (null ⇒ skip).
    /// @param d_acc_b   Optional β integrate output (null ⇒ skip).
    /// @param xc        PADE or PBE/PBEsol/RevPBE/RPBE; GGA requires ATV_HAS_PW.
    /// @return Device energy view on the chain stream.
    KsEnergyView run_uks(const DeviceProduct* d_prods_a, int nprod_a,
                         const DeviceProduct* d_prods_b, int nprod_b,
                         const double* d_n_ion = nullptr,
                         const double* d_v_loc = nullptr,
                         double* d_acc_a = nullptr, double* d_acc_b = nullptr,
                         cpu::xc::XCType xc = cpu::xc::XCType::PADE);

    /// @brief Upload the Γ compact grid and prepare spin fields before SCF.
    /// @param grid Screened basis values and quadrature weights in atomic units.
    /// @param nb Number of atomic orbitals.
    /// @param xc Spin functional.
    void prepare_compact_uks(const cpu::gpw::CompactBasisGrid& grid, int nb,
                             cpu::xc::XCType xc);

    /// @brief Evaluate both spin channels on the prepared compact support.
    /// @param pa Alpha density matrix on device.
    /// @param pb Beta density matrix on device.
    /// @param ions Ionic density on device [Bohr⁻³], or null.
    /// @param local Local pseudopotential on device [Ha], or null.
    /// @param va Output alpha AO potential on device [Ha].
    /// @param vb Output beta AO potential on device [Ha].
    /// @return Grid energy terms [Ha].
    KsEnergyView run_compact_uks(const double* pa, const double* pb,
                                 const double* ions, const double* local,
                                 double* va, double* vb);

    /// @brief Build spin potentials and energies from two device density grids.
    /// Both densities have length ntot() and are left intact. Ionic density
    /// and local PP are optional, as in run_uks().
    KsEnergyView run_uks_from_rho(const double* d_rho_a, const double* d_rho_b,
                                  const double* d_n_ion, const double* d_v_loc,
                                  cpu::xc::XCType xc);

    /// @brief Device pointer to last V_eff (RKS) / V_eff^α (UKS) [Hartree].
    const double* d_veff() const { return d_veff_; }
    /// @brief Device pointer to last V_eff^β (null before prepare_uks).
    const double* d_veff_b() const { return d_veff_b_; }
    /// @brief Device pointer to last ρ (total; length npts).
    const double* d_rho() const { return d_rho_; }
    /// @brief Device pointer to last ρ_α (null before prepare_uks).
    const double* d_rho_a() const { return d_rho_a_; }
    /// @brief Device pointer to last ρ_β (null before prepare_uks).
    const double* d_rho_b() const { return d_rho_b_; }
    /// @brief Device pointer to last V_es (length npts).
    const double* d_v_es() const { return d_v_es_; }
    /// @brief Device pointer to last V_xc (RKS) / V_xc^α (UKS).
    const double* d_vxc() const { return d_vxc_; }
    /// @brief Device pointer to last V_xc^β (null before prepare_uks).
    const double* d_vxc_b() const { return d_vxc_b_; }

    long ntot() const { return ntot_; }
    double weight() const { return weight_; }
    const CollocateGridDesc& coll_grid() const { return coll_grid_; }
    cudaStream_t stream() const { return stream_; }

  private:
    void require_uks_fields_(cpu::xc::XCType xc) const;
    void build_uks_fields_(const double* d_n_ion, const double* d_v_loc,
                           cpu::xc::XCType xc);
};

/// @brief Multi-grid product collocate → fine KS → restrict → integrate.
///
/// Mirrors the CPU Γ multigrid fragment:
///   for l: ρ_l = collocate(prods_l on level l)
///   ρ_fine = ρ_0 + Σ_{l>0} prolong_fft(ρ_l)
///   (V_eff, energies) = KS(ρ_fine) on finest grid
///   for l: V_l = (l==0 ? V_eff : restrict_fft(V_eff)); integrate prods_l vs V_l
///
/// Stage unit only — continuous product shapes (same footholds as single-grid
/// chain), not full collint screening / P-scatter / public `GpwDft`.
class KsMultiGridChainDevice {
    MultigridDesc mg_{};
    cudaStream_t stream_ = nullptr;
    int nlev_ = 0;

    std::unique_ptr<KsChainDevice> fine_;
    /// Transfer engine for level l>0 → fine (index l-1).
    std::vector<std::unique_ptr<MultigridTransferDevice>> xfer_;

    std::vector<double*> d_rho_level_; ///< per-level collocate buffers
    std::vector<double*> d_v_level_;   ///< restricted V for l>0 (l=0 uses fine)
    double* d_rho_fine_ = nullptr;     ///< accumulated fine density
    double* d_prolong_scratch_ = nullptr; ///< one fine-sized prolong buffer

  public:
    /// @brief Allocate fine KS chain + per-level buffers + spectral transfers.
    /// @param mg Multigrid (finest first; ≥1 level; shared L).
    /// @param stream CUDA stream (default if null).
    explicit KsMultiGridChainDevice(const MultigridDesc& mg,
                                    cudaStream_t stream = nullptr);
    ~KsMultiGridChainDevice();

    KsMultiGridChainDevice(const KsMultiGridChainDevice&) = delete;
    KsMultiGridChainDevice& operator=(const KsMultiGridChainDevice&) = delete;

    /// @brief Multi-grid chain launch.
    ///
    /// @param d_prods_by_level Host array of device product pointers, length
    ///        nlevels. Level l may be null only if nprod_by_level[l]==0.
    /// @param nprod_by_level   Host array of product counts, length nlevels.
    ///        At least one level must have nprod > 0.
    /// @param d_n_ion Optional ionic density on the **fine** grid.
    /// @param d_v_loc Optional local PP on the **fine** grid.
    /// @param d_acc_by_level Optional host array of device acc pointers (length
    ///        nlevels). Null array ⇒ skip all integrate. Per-level null ⇒ skip
    ///        that level. Each non-null buffer length = nprod_by_level[l].
    /// @param xc Fine-grid XC: PADE or PBE/PBEsol/RevPBE/RPBE (RKS only).
    KsEnergyView run(const DeviceProduct* const* d_prods_by_level,
                     const int* nprod_by_level, const double* d_n_ion = nullptr,
                     const double* d_v_loc = nullptr,
                     double* const* d_acc_by_level = nullptr,
                     cpu::xc::XCType xc = cpu::xc::XCType::PADE);

    /// @brief Collocate every level and prolong the sum onto the fine grid.
    ///        The potentials of the last `run` stay valid.
    /// @param d_prods_by_level,nprod_by_level As in `run`.
    /// @return Device density on the fine grid [Bohr⁻³], valid until the next
    ///         `collocate` or `run`.
    const double* collocate(const DeviceProduct* const* d_prods_by_level,
                            const int* nprod_by_level);

    /// @brief V_eff [Hartree] the last `run` integrated on level `l`. Levels
    ///        without products keep no potential.
    const double* d_veff(int l) const {
        return l ? d_v_level_[static_cast<std::size_t>(l)] : fine_->d_veff();
    }

    const KsChainDevice& fine_chain() const { return *fine_; }
    const MultigridDesc& multigrid() const { return mg_; }
    int nlevels() const { return nlev_; }
    cudaStream_t stream() const { return stream_; }
};

} // namespace internal
} // namespace gpw
} // namespace cuda
} // namespace ATV
