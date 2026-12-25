#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
/// @file cuda/gpw/gpw_solver.cu
/// @brief `cuda::gpw::GpwDft` — Γ and multi-k RKS/UKS DIIS.
///
/// Hybrid composition (stated):
///   * host — Γ STVnl (S/T + KB Vnl via add_nonlocal_kb_k@Γ) / product-list
///     build; Bloch AO or product phases (once);
///     multi-k payload diag / cold-start; Gamma single-grid sparse AO force
///     coefficient setup once per geometry; host force assembly for UKS,
///     multigrid and multi-k, and fixed-P stress assembly
///   * device — product collocate + KS + product integrate (mid-SCF):
///     single-grid RKS device product KS (`KsChainDevice` + PBC min-image
///     collocate/integrate — cuda-gpw-product-collocate-pbc) + device
///     H=H0+V / DIIS; multigrid RKS mid-SCF defaults to **device monom**
///     pack→`KsMultiGridChainDevice`→scatter with collint group max\|w\| +
///     group Ltot window (cuda-gpw-multigrid-device-ks; host collint opt-in
///     `ATV_GPW_CUDA_HOST_MG=1`); collinear UKS
///     `KsChainDevice::run_uks`;
///     multi-k **device phased STVnl** via `KpointStvnlDevice`
///     (cuda-gpw-kpoint-device-stvnl; S/T device; Vnl zero or host-KB H2D);
///     multi-k single-grid: dense χ^k contractions, resident density and KS
///     fields; multi-k multigrid: phase P_k into real cell density matrices,
///     reuse the Γ product chain, then phase the cell potentials into H_k;
///     **device H residency into DIIS residual** (cuda-gpw-kpoint-h-residency;
///     mid-SCF no full \(H_k\) D2H→re-H2D for residual; D2D RM→CM ingest) +
///     **multi-k mid-SCF Pulay DIIS + batched cuSOLVER + density** via
///     `internal::KpointDiisEigenDevice` (cuda-gpw-kpoint-device-diis);
///     **Γ RKS mid-SCF H=H0+V on device** (cuda-gpw-device-h-assemble; no
///     mid-iter V_AO D2H) + Pulay DIIS + cuSOLVER eigen + density via
///     `internal::AoDiisEigenDevice` (cuda-gpw-device-diis-eigen);
///     **Γ RKS final payload C/ε from device eigen** (cuda-gpw-device-payload;
///     no host re-diag of H at the SCF boundary; D2H C/eps/P/H once);
///     **Γ UKS final dual payload C/ε from dual device eigen**
///     (cuda-gpw-uks-payload-device; no host dual diagonalize_fock);
///     UKS dual α/β mid-SCF H on device (cuda-gpw-uks-h-assemble) + dual
///     DIIS (cuda-gpw-uks-device-diis);
///     **device P→weight + acc→V_AO scatter** via
///     `internal::ProductWeightPackDevice` (cuda-gpw-device-weight-pack);
///     Gamma RKS single-grid forces consume accepted P, raw physical-H W,
///     resident V_eff/V_es and cold sparse AO/grid tables on the same stream.
/// Gamma single-grid final scientific payload is retrieved only after its
/// force contractions complete. Other paths retain their stated host boundary.
/// Mid-SCF product work borrows the execution owner's non-default stream.
/// Standalone calls own a Backend; nested calls use their parent Backend.

#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#include "internal/scf_control.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/frame/precision.cuh"

#include "atomiverse/core/gpw/internal/diis_gate.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_stress.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/ks_grid_build.h"
#include "atomiverse/cpu/gpw/internal/local_pp.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cuda/gpw/internal/ao_diis_eigen.cuh"
#include "atomiverse/cuda/gpw/internal/gpw_forces.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_collocate.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_diis_eigen.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_integrate.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_stvnl.cuh"
#include "atomiverse/cuda/gpw/internal/ks_chain.cuh"
#include "atomiverse/cuda/gpw/internal/product_collocate.cuh"
#include "atomiverse/cuda/gpw/internal/product_weight_pack.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#if defined(ATV_GPU_HIP) || __has_include(<cuda_profiler_api.h>)
#include <atomiverse/cuda/device/compat/cuda_profiler_api.h>
#else
// Minimal CUDA runtime packages omit the optional profiler header. These
// stable C runtime entry points are exported by the already-linked cudart.
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);
#endif
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ATV {
namespace cuda {
namespace gpw {
namespace {

using GpwAtom = cpu::gpw::internal::GpwAtom;
using cpu::gpw::basis_function_radius;
using cpu::gpw::build_compact_basis_grid;
using cpu::gpw::CompactBasisGrid;
using cpu::gpw::contracted_ST_periodic;
using cpu::gpw::GridBasisFunction;
using cpu::gpw::gth_nonlocal;
using cpu::gpw::integrate_potential;
using cpu::gpw::local_pp_grid;
using cpu::gpw::make_uniform_grid;
using cpu::gpw::multigrid_collocate_rho;
using cpu::gpw::multigrid_integrate_veff;
using cpu::gpw::pair_image_counts;
using cpu::gpw::Prim;
using cpu::gpw::PrimContrib;
using cpu::gpw::PrimRef;
using cpu::gpw::UniformGrid;
using cpu::linalg::build_density_matrix;
using cpu::linalg::CanonicalOrth;
using cpu::linalg::diagonalize_fock;
using cpu::linalg::RealMatrix;
using internal::AoDiisEigenDevice;
using internal::collocate_integrate_rho;
using internal::CollocateGridDesc;
using internal::DevicePrimContrib;
using internal::DevicePrimRef;
using internal::DeviceProduct;
using internal::DeviceProductGeom;
using internal::KpointBasisDevice;
using internal::KpointCollocateDevice;
using internal::KpointDiisEigenDevice;
using internal::KpointIntegrateDevice;
using internal::KpointStvnlDevice;
using internal::KsChainDevice;
using internal::KsChainEnergies;
using internal::KsEnergyView;
using internal::KsMultiGridChainDevice;
using internal::MultigridDesc;
using internal::ProductWeightPackDevice;
using internal::ScfControl;

constexpr double kBuildScreen = 1.0e-14;
/// DIIS subspace reset when energy rises by more than this [Ha]. Device KS
/// residual (cuFFT / tree reductions) can make pure Pulay non-stationary on
/// multi-center systems (water class); clearing history restarts the warm-up
/// path. H₂-class dual-gates stay within stated tols.
constexpr double kDiisAscentResetHa = 1.0e-3;
/// Matches CPU product mass-margin drop (multigrid.cpp); drop monoms below
/// `eps * kProductMassMargin` when packing live density weights.
constexpr double kProductMassMargin = 1.0e-4;
/// Fine-level monom sphere eps factor (product-collocate-pbc Si charge hold).
constexpr double kSphereRadiusEpsFine = kProductMassMargin;
/// Coarse-level monom sphere eps factor. Matches CPU collint `kProductWindowEps`
/// (multigrid.cpp) — monom continuous lacks cmax refine, so fine stays
/// mass-margin (product-si); coarse uses collint-class 0.02 with group mag +
/// group Ltot (L_win). Not an eps-fit scan: same constant as host collint.
constexpr double kSphereRadiusEpsCoarse = 2.0e-2;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("cuda::gpw::GpwDft: ") + what
                                 + ": " + cudaGetErrorString(e));
}

/// @brief c[i] = a[i] + b[i] (device; used for H0=T+Vpp and H=H0+V).
__global__ void add_mats_kernel(const double* __restrict__ a,
                                const double* __restrict__ b,
                                double* __restrict__ c, int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                  + static_cast<int>(threadIdx.x);
    if (i < n)
        c[i] = a[i] + b[i];
}

void launch_add_mats(const double* a, const double* b, double* c, int n,
                     cudaStream_t stream) {
    if (n <= 0)
        return;
    constexpr int kB = 256;
    const int grid = (n + kB - 1) / kB;
    add_mats_kernel<<<grid, kB, 0, stream>>>(a, b, c, n);
    check_cuda(cudaGetLastError(), "add_mats_kernel");
}

/// @brief Device Re ⟨P,M⟩ for complex CM: sum_i (Pr Mr + Pi Mi); signed physical weight.
__global__ void re_dot_cm_kernel(const double* __restrict__ P,
                                 const double* __restrict__ M, int n2,
                                 double weight, double* __restrict__ out) {
    // P,M as interleaved re/im pairs: length 2*n_complex = 2*(nb*nb).
    // n2 = nb*nb complex elements; storage is 2*n2 doubles.
    __shared__ double s[256];
    double local = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < n2;
         i += static_cast<int>(blockDim.x)) {
        const double pr = P[2 * i];
        const double pi = P[2 * i + 1];
        const double mr = M[2 * i];
        const double mi = M[2 * i + 1];
        local += pr * mr + pi * mi;
    }
    s[threadIdx.x] = local;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0;
         stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride)
            s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        *out += weight * s[0];
}

struct Energy {
    double kinetic, potential, beta_kinetic, beta_potential;
    double electrostatic, xc, total;
};

__global__ void finish_energy(Energy* energy, KsEnergyView grid,
                              KsChainEnergies diagnostic, double self,
                              double overlap) {
    energy->kinetic += energy->beta_kinetic;
    energy->potential += energy->beta_potential;
    energy->potential += grid.local ? *grid.local : diagnostic.e_locgrid;
    energy->electrostatic =
        (grid.hartree ? *grid.hartree : diagnostic.e_hartree) - self + overlap;
    energy->xc = grid.xc ? *grid.xc : diagnostic.e_xc;
    energy->total = energy->kinetic + energy->potential + energy->electrostatic
                    + energy->xc;
}

// Analytic core self-energy of one normalized Gaussian core: z²/(2 rloc √π).
double core_self_energy(const GpwAtom& a) {
    return a.z_val * a.z_val / (2.0 * a.rloc * std::sqrt(M_PI));
}

// Ionic core density n_ion(r) = Σ_A z_A (2π rloc²)^{-3/2} exp(-|r-R|²/(2 rloc²)).
std::vector<double> ionic_density(const UniformGrid& grid,
                                  const std::vector<GpwAtom>& atoms,
                                  bool periodic) {
    const long ng = grid.npts();
    std::vector<double> n(static_cast<std::size_t>(ng), 0.0);
    for (long g = 0; g < ng; ++g) {
        double r[3];
        grid.point(g, r);
        double s = 0.0;
        for (const auto& a : atoms) {
            const double s2 = a.rloc * a.rloc;
            const double norm = a.z_val * std::pow(2.0 * M_PI * s2, -1.5);
            double dx = r[0] - a.pos[0], dy = r[1] - a.pos[1],
                   dz = r[2] - a.pos[2];
            if (periodic) {
                dx -= grid.L[0] * std::nearbyint(dx / grid.L[0]);
                dy -= grid.L[1] * std::nearbyint(dy / grid.L[1]);
                dz -= grid.L[2] * std::nearbyint(dz / grid.L[2]);
            }
            s += norm * std::exp(-(dx * dx + dy * dy + dz * dz) / (2.0 * s2));
        }
        n[static_cast<std::size_t>(g)] = s;
    }
    return n;
}

// Γ nonlocal GTH onto Vpp when local_pp_on_grid (local SR is on the grid).
//
// Uses the same separable Kleinman–Bylander assembly as CPU Γ
// (`add_nonlocal_kb`) via the shared multi-k path at κ=0. The previous
// per-pair `gth_nonlocal` form only lattice-imaged the ket and missed
// bra-image / Bloch projector sums — H₂ (empty NL) and large-cell water
// hid it; Si-class GTH nonlocal first-iter E was ~2× CPU (tip GH200
// 1144059 / 1144870; primary residual for product-si-gate +
// multigrid-si-energy-path).
void add_nonlocal_contracted(RealMatrix& Vpp,
                             const std::vector<GridBasisFunction>& basis,
                             const std::vector<GpwAtom>& atoms,
                             const std::vector<double>& radii,
                             const double cell[3], const int mimg[3]) {
    bool any_nl = false;
    for (const auto& at : atoms)
        if (!at.nonlocal.empty()) {
            any_nl = true;
            break;
        }
    if (!any_nl)
        return;

    const int nb = static_cast<int>(basis.size());
    cpu::gpw::internal::KPoint g{};
    g.frac[0] = g.frac[1] = g.frac[2] = 0.0;
    g.weight = 1.0;
    const std::vector<cpu::gpw::internal::KPoint> kpts{g};
    using Cplx = std::complex<double>;
    using CplxMatrix = cpu::gpw::internal::CplxMatrix;
    std::vector<CplxMatrix> V_k(1, xt::zeros<Cplx>({nb, nb}));
    cpu::gpw::internal::add_nonlocal_kb_k(V_k, basis, atoms, radii, cell, mimg,
                                          kBuildScreen, kpts);
    const CplxMatrix& Vk = V_k[0];
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < nb; ++j) {
            // Γ: Hermitian real; imag part is numerical noise only.
            Vpp(i, j) += Vk(i, j).real();
        }
    }
}

void build_STVpp(const std::vector<GpwAtom>& atoms,
                 const std::vector<GridBasisFunction>& basis,
                 const std::vector<double>& radii, const double cell[3],
                 bool periodic, bool grid_loc, const int mimg[3], RealMatrix& S,
                 RealMatrix& T, RealMatrix& Vpp) {
    const int nb = static_cast<int>(basis.size());
    S = xt::zeros<double>({nb, nb});
    T = xt::zeros<double>({nb, nb});
    Vpp = xt::zeros<double>({nb, nb});
    for (int i = 0; i < nb; ++i) {
        if (basis[static_cast<std::size_t>(i)].empty())
            continue;
        for (int j = i; j < nb; ++j) {
            if (basis[static_cast<std::size_t>(j)].empty())
                continue;
            if (cpu::gpw::internal::pair_overlap_bound(
                    basis[static_cast<std::size_t>(i)],
                    basis[static_cast<std::size_t>(j)], cell, periodic)
                < cpu::gpw::internal::kGammaPairScreen)
                continue;
            const double reach = radii[static_cast<std::size_t>(i)]
                                 + radii[static_cast<std::size_t>(j)];
            double s_ij = 0.0, t_ij = 0.0;
            contracted_ST_periodic(basis[static_cast<std::size_t>(i)],
                                   basis[static_cast<std::size_t>(j)], cell,
                                   mimg, reach, s_ij, t_ij);
            S(i, j) = s_ij;
            T(i, j) = t_ij;
            if (i != j) {
                S(j, i) = s_ij;
                T(j, i) = t_ij;
            }
        }
    }
    if (grid_loc)
        add_nonlocal_contracted(Vpp, basis, atoms, radii, cell, mimg);
    // Analytic local SR when !grid_loc is not offered on the device first
    // slice (fail-closed in validate); local is always on the grid.
    (void)grid_loc;
}

// Γ RKS final payload: AoDiisEigenDevice::eigen_from_device (device-payload).
// Γ UKS final payload: dual eigen_from_device (uks-payload-device) — no host
// diagonalize_fock re-diag of Ha/Hb.

/// @brief ⟨S²⟩ from boundary-downloaded α/β MO coefficients (payload only).
double spin_contamination_s2(const RealMatrix& Ca, const RealMatrix& Cb,
                             const RealMatrix& S, int n_alpha, int n_beta) {
    const double sz = 0.5 * static_cast<double>(n_alpha - n_beta);
    double ov = 0.0;
    if (n_alpha > 0 && n_beta > 0) {
        const RealMatrix Ca_occ =
            xt::view(Ca, xt::all(), xt::range(0, n_alpha));
        const RealMatrix Cb_occ = xt::view(Cb, xt::all(), xt::range(0, n_beta));
        const RealMatrix Sab =
            xt::linalg::dot(xt::transpose(Ca_occ), xt::linalg::dot(S, Cb_occ));
        for (int i = 0; i < n_alpha; ++i)
            for (int j = 0; j < n_beta; ++j) {
                const double s = Sab(i, j);
                ov += s * s;
            }
    }
    return sz * (sz + 1.0) + static_cast<double>(n_beta) - ov;
}

CollocateGridDesc to_coll(const UniformGrid& g, double eps_win = 1.0e-14) {
    CollocateGridDesc d;
    for (int i = 0; i < 3; ++i) {
        d.n[i] = g.n[i];
        d.L[i] = g.L[i];
        d.origin[i] = g.origin[i];
    }
    // CUDA GPW product rejects nonperiodic; collocate/integrate always
    // sphere-window PBC (cuda-gpw-product-collocate-pbc).
    d.periodic = true;
    d.eps_win = eps_win;
    return d;
}

cpu::xc::XCType to_ks_xc(cpu::xc::XCType xc) {
    if (xc == cpu::xc::XCType::PADE || cpu::xc::is_pbe_family(xc))
        return xc;
    throw std::invalid_argument(
        "cuda::gpw::GpwDft: xc has no device path — only cpu::xc::XCType::PADE "
        "and the PBE family. Use cpu::gpw::GpwDft for other "
        "functionals.");
}

struct DeviceKsBuffers {
    double* d_n_ion = nullptr;
    double* d_v_loc = nullptr;
    DeviceProduct* d_prods = nullptr;   ///< RKS products / UKS α
    DeviceProduct* d_prods_b = nullptr; ///< UKS β products
    double* d_acc = nullptr;            ///< RKS acc / UKS α
    double* d_acc_b = nullptr;          ///< UKS β acc
    int nprod_cap = 0;
    long npts = 0;

    void alloc_grids(long n) {
        free_grids();
        npts = n;
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        check_cuda(ATV::cuda::device_malloc(&d_n_ion, bytes), "malloc d_n_ion");
        check_cuda(ATV::cuda::device_malloc(&d_v_loc, bytes), "malloc d_v_loc");
    }
    void ensure_prods(int nprod, bool uks = false) {
        if (nprod <= nprod_cap && (!uks || d_prods_b != nullptr))
            return;
        free_prods();
        nprod_cap = nprod;
        if (nprod <= 0)
            return;
        check_cuda(
            ATV::cuda::device_malloc(&d_prods, static_cast<size_t>(nprod)
                                                   * sizeof(DeviceProduct)),
            "malloc d_prods");
        check_cuda(ATV::cuda::device_malloc(&d_acc, static_cast<size_t>(nprod)
                                                        * sizeof(double)),
                   "malloc d_acc");
        if (uks) {
            check_cuda(ATV::cuda::device_malloc(&d_prods_b,
                                                static_cast<size_t>(nprod)
                                                    * sizeof(DeviceProduct)),
                       "malloc d_prods_b");
            check_cuda(
                ATV::cuda::device_malloc(&d_acc_b, static_cast<size_t>(nprod)
                                                       * sizeof(double)),
                "malloc d_acc_b");
        }
    }
    void free_grids() {
        if (d_n_ion)
            cudaFree(d_n_ion);
        if (d_v_loc)
            cudaFree(d_v_loc);
        d_n_ion = d_v_loc = nullptr;
        npts = 0;
    }
    void free_prods() {
        if (d_prods)
            cudaFree(d_prods);
        if (d_prods_b)
            cudaFree(d_prods_b);
        if (d_acc)
            cudaFree(d_acc);
        if (d_acc_b)
            cudaFree(d_acc_b);
        d_prods = d_prods_b = nullptr;
        d_acc = d_acc_b = nullptr;
        nprod_cap = 0;
    }
    void free() {
        free_grids();
        free_prods();
    }
    ~DeviceKsBuffers() { free(); }
};

/// RAII device buffer (move-only; typed via as<T>()).
struct DeviceBuf {
    void* p = nullptr;
    DeviceBuf() = default;
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : p(o.p) { o.p = nullptr; }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            if (p)
                cudaFree(p);
            p = o.p;
            o.p = nullptr;
        }
        return *this;
    }
    ~DeviceBuf() {
        if (p)
            cudaFree(p);
    }
    template <typename T>
    void upload(const std::vector<T>& host, cudaStream_t stream,
                const char* label) {
        if (host.empty())
            return;
        const auto bytes = host.size() * sizeof(T);
        check_cuda(ATV::cuda::device_malloc(&p, bytes), label);
        check_cuda(cudaMemcpyAsync(p, host.data(), bytes,
                                   cudaMemcpyHostToDevice, stream),
                   label);
        check_cuda(cudaStreamSynchronize(stream), label);
    }
    template <typename T>
    T* as() {
        return static_cast<T*>(p);
    }
    template <typename T>
    const T* as() const {
        return static_cast<const T*>(p);
    }
};

struct ScfTrace {
    double energy, change, alpha, beta;
};

__global__ void assess(ScfControl* state, const Energy* energy, const double* a,
                       const double* b, double tol, double residual_tol,
                       bool reset_on_ascent, ScfTrace* trace) {
    if (state->status.verdict != Verdict::Continue)
        return;
    auto& metrics = state->status.metrics;
    const double previous = state->previous;
    const double current = energy->total;
    const double delta = current - previous;
    metrics.residual = b ? fmax(*a, *b) : *a;
    state->retain = ATV::gpw::internal::diis_gate(
        previous, current, metrics.residual, tol, residual_tol);
    state->reset = reset_on_ascent && delta > kDiisAscentResetHa;
    const double ev = current * units::kHartreeInEv;
    metrics.energy_change =
        isnan(previous) ? INFINITY : fabs(ev - metrics.energy);
    metrics.energy = ev;
    state->previous = current;
    if (trace)
        trace[state->trace_count++] = {current, isnan(previous) ? 0. : delta,
                                       *a, b ? *b : 0.};
}

__global__ void vote_gate(const ScfControl* state, Verdict* vote) {
    if (state->status.verdict == Verdict::Continue)
        *vote = state->retain ? Verdict::Converged : Verdict::Continue;
}

// One workspace per solve. Complex contractions accumulate in stream order
// with the signed quadrature weights, independently of the DIIS Gram metric.
class EnergyWorkspace {
    DeviceBuf storage_;
    cudaStream_t stream_;

  public:
    explicit EnergyWorkspace(cudaStream_t stream) : stream_(stream) {
        check_cuda(ATV::cuda::device_malloc(&storage_.p, sizeof(Energy)),
                   "allocate GPW energy");
    }
    Energy* begin() {
        check_cuda(cudaMemsetAsync(storage_.p, 0, sizeof(Energy), stream_),
                   "clear GPW energy");
        return storage_.as<Energy>();
    }
    void finish(KsEnergyView grid, double self, double overlap,
                KsChainEnergies diagnostic = {}) {
        finish_energy<<<1, 1, 0, stream_>>>(storage_.as<Energy>(), grid,
                                            diagnostic, self, overlap);
        check_cuda(cudaGetLastError(), "finish GPW energy");
    }
    void check(ScfControl* state, const double* a, const double* b, double tol,
               double residual_tol, bool reset_on_ascent,
               ScfTrace* trace) const {
        assess<<<1, 1, 0, stream_>>>(state, storage_.as<Energy>(), a, b, tol,
                                     residual_tol, reset_on_ascent, trace);
        check_cuda(cudaGetLastError(), "GPW density gate");
    }
    double download(GpwResult& result) const {
        Energy host;
        check_cuda(cudaMemcpyAsync(&host, storage_.p, sizeof(host),
                                   cudaMemcpyDeviceToHost, stream_),
                   "retrieve GPW energy");
        check_cuda(cudaStreamSynchronize(stream_), "sync GPW energy");
        result.e_kinetic = host.kinetic;
        result.e_nonlocal = 0.0;
        result.e_loc_sr = host.potential;
        result.e_es = host.electrostatic;
        result.e_xc = host.xc;
        return host.total;
    }
};

/// Read-only device copy of the shared AO product assembly.
struct DeviceProductTables {
    struct Level {
        DeviceBuf geom, task_beg, task_end;
        int ntask = 0;
    };
    DeviceBuf prims, contribs;
    std::vector<Level> levels;
    std::vector<int> counts;

    DeviceProductTables(const cpu::gpw::ProductSet& products, bool bloch,
                        cudaStream_t stream)
        : levels(products.by_level.size()), counts(levels.size()) {
        std::vector<DevicePrimRef> h_prims;
        std::vector<DevicePrimContrib> h_contribs;
        h_prims.reserve(products.prims.size());
        h_contribs.reserve(products.contribs.size());
        for (const auto& p : products.prims)
            h_prims.push_back({p.cbeg, p.cn});
        for (const auto& c : products.contribs)
            h_contribs.push_back({c.mu, c.coeff});
        prims.upload(h_prims, stream, "upload product primitives");
        contribs.upload(h_contribs, stream, "upload product contributors");

        for (std::size_t l = 0; l < levels.size(); ++l) {
            auto& level = levels[l];
            std::vector<DeviceProductGeom> geom;
            geom.reserve(products.by_level[l].size());
            for (const auto& p : products.by_level[l]) {
                auto g = internal::to_device_geom(p.p, p.pc, p.ra, p.rb, p.la,
                                                  p.lb, p.ua, p.ub, p.k);
                g.cell = bloch ? p.tcell : 0;
                geom.push_back(g);
            }
            counts[l] = static_cast<int>(geom.size());
            level.geom.upload(geom, stream, "upload product geometry");

            const auto& tasks = products.tasks_by_level[l];
            std::vector<int> beg, end;
            beg.reserve(tasks.size());
            end.reserve(tasks.size());
            for (const auto& task : tasks) {
                beg.push_back(task.beg);
                end.push_back(task.end);
            }
            level.ntask = static_cast<int>(tasks.size());
            level.task_beg.upload(beg, stream, "upload product task begins");
            level.task_end.upload(end, stream, "upload product task ends");
        }
    }
};

/// Mutable work shared by the Γ and Bloch multigrid KS paths.
class ProductMultigridWorkspace {
    const DeviceProductTables& tables_;
    std::unique_ptr<KsMultiGridChainDevice> chain_;
    std::vector<DeviceBuf> products_, integrals_;
    std::vector<DeviceProduct*> d_products_;
    std::vector<double*> d_integrals_;

  public:
    ProductMultigridWorkspace(const cpu::gpw::MultiGrid& mg,
                              const DeviceProductTables& tables, double eps,
                              cudaStream_t stream)
        : tables_(tables), products_(mg.levels.size()),
          integrals_(mg.levels.size()), d_products_(mg.levels.size()),
          d_integrals_(mg.levels.size()) {
        MultigridDesc desc;
        for (std::size_t l = 0; l < mg.levels.size(); ++l) {
            const double window =
                eps * (l == 0 ? kSphereRadiusEpsFine : kSphereRadiusEpsCoarse);
            desc.levels.push_back(to_coll(mg.levels[l], window));
            const int count = tables_.counts[l];
            if (count == 0)
                continue;
            check_cuda(ATV::cuda::device_malloc(&products_[l].p,
                                                static_cast<size_t>(count)
                                                    * sizeof(DeviceProduct)),
                       "allocate multigrid product weights");
            check_cuda(ATV::cuda::device_malloc(&integrals_[l].p,
                                                static_cast<size_t>(count)
                                                    * sizeof(double)),
                       "allocate multigrid product integrals");
            d_products_[l] = products_[l].as<DeviceProduct>();
            d_integrals_[l] = integrals_[l].as<double>();
        }
        chain_ = std::make_unique<KsMultiGridChainDevice>(desc, stream);
    }

    const KsChainDevice& fine_chain() const { return chain_->fine_chain(); }

    KsEnergyView run(ProductWeightPackDevice& pack, const double* d_density,
                     const double* d_ion, const double* d_local,
                     double eps_drop, cpu::xc::XCType xc) {
        for (std::size_t l = 0; l < tables_.levels.size(); ++l) {
            const auto& level = tables_.levels[l];
            pack.pack_weights(d_density, level.geom.as<DeviceProductGeom>(),
                              d_products_[l], tables_.counts[l], eps_drop);
            pack.apply_group_max_mag(d_products_[l], level.task_beg.as<int>(),
                                     level.task_end.as<int>(), level.ntask);
        }
        const auto energy =
            chain_->run(d_products_.data(), tables_.counts.data(), d_ion,
                        d_local, d_integrals_.data(), xc);
        bool first = true;
        for (std::size_t l = 0; l < tables_.levels.size(); ++l) {
            const int n = tables_.counts[l];
            if (n == 0)
                continue;
            const auto* geom = tables_.levels[l].geom.as<DeviceProductGeom>();
            const auto& grid = chain_->multigrid().levels[l];
            const double weight = grid.weight();
            if (first)
                pack.scatter_acc(geom, d_integrals_[l], n, weight);
            else
                pack.scatter_acc_add(geom, d_integrals_[l], n, weight);
            first = false;
        }
        return energy;
    }
};

// D_t = sum_k w_k Re(P_k exp(-2πi k·t)), column-major within each cell.
__global__ void accumulate_product_density(const double2* density,
                                           const double2* phases, int nn,
                                           std::size_t count, double weight,
                                           double* stack) {
    const auto i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const double2 p = density[i % nn];
        const double2 phase = phases[i / nn];
        stack[i] += weight * (p.x * phase.x - p.y * phase.y);
    }
}

// Fourier-sum the real cell potentials with the conjugate phase. Convert CM
// V(t) to the row-major H_k layout used at the k-DIIS ingest boundary.
__global__ void assemble_product_h(const double* potential,
                                   const double2* phases, const double2* h0,
                                   int nb, int cells, double2* h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int nn = nb * nb;
    if (i >= nn)
        return;
    const int cm = i / nb + (i % nb) * nb;
    double2 value = h0[i];
    for (int c = 0; c < cells; ++c) {
        const double v = potential[static_cast<std::size_t>(c) * nn + cm];
        value.x += phases[c].x * v;
        value.y -= phases[c].y * v;
    }
    h[i] = value;
}

// Multi-k SCF uses the same device residual for both grid representations.

using cpu::gpw::internal::CplxMatrix;
using cpu::gpw::internal::KOrth;
using Cplx = std::complex<double>;

CplxMatrix density_from_fixed_k(const CplxMatrix& C, int n_occ,
                                double occupation) {
    const int nb = static_cast<int>(C.shape(0));
    CplxMatrix P = xt::zeros<Cplx>({nb, nb});
    const int m = static_cast<int>(C.shape(1));
    const int nfill = std::min(m, n_occ);
    for (int o = 0; o < nfill; ++o) {
        for (int i = 0; i < nb; ++i) {
            const Cplx ci = occupation * C(i, o);
            for (int j = 0; j < nb; ++j)
                P(i, j) += ci * std::conj(C(j, o));
        }
    }
    return P;
}

} // namespace

using GpwStep = std::function<void()>;
namespace {
#ifndef ATV_GPU_HIP
__global__ void phase_enabled(const ScfControl* state,
                              cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, state->status.verdict == Verdict::Continue);
}

// Capture only the numerical body. The driver retains ownership of phase
// order, criterion dispatch and the parent stream for nested execution.
void capture_phase(GraphRing& ring, GpwStep& phase, ScfControl* state,
                   bool advance, cudaStream_t stream) {
    ring.build([&](int) {
        cudaGraph_t graph = nullptr;
        check_cuda(cudaGraphCreate(&graph, 0), "create GPW graph");
        bool capturing = false;
        cudaGraph_t captured = nullptr;
        try {
            // Larger cuSOLVER decompositions use nodes that are invalid
            // inside an IF body. Capture the orbital phase at the root.
            // Pulay updates, solver status and trial commits check updating()
            // on device. All unguarded library outputs are scratch.
            cudaGraph_t body = graph;
            if (!advance) {
                cudaGraphConditionalHandle handle;
                check_cuda(cudaGraphConditionalHandleCreate(
                               &handle, graph, 0, cudaGraphCondAssignDefault),
                           "create GPW predicate");
                cudaKernelNodeParams gate{};
                gate.func = reinterpret_cast<void*>(phase_enabled);
                gate.gridDim = gate.blockDim = dim3(1);
                void* args[] = {&state, &handle};
                gate.kernelParams = args;
                cudaGraphNode_t root, branch;
                check_cuda(
                    cudaGraphAddKernelNode(&root, graph, nullptr, 0, &gate),
                    "GPW phase gate");
                cudaGraphNodeParams params{};
                params.type = cudaGraphNodeTypeConditional;
                params.conditional.handle = handle;
                params.conditional.type = cudaGraphCondTypeIf;
                params.conditional.size = 1;
                check_cuda(cudaGraphAddNode(&branch, graph, &root, nullptr, 1,
                                            &params),
                           "GPW conditional phase");
                body = params.conditional.phGraph_out[0];
            }
            check_cuda(
                cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0,
                                              cudaStreamCaptureModeThreadLocal),
                "capture GPW phase");
            capturing = true;
            phase();
            capturing = false;
            check_cuda(cudaStreamEndCapture(stream, &captured),
                       "end GPW capture");
        } catch (...) {
            if (capturing)
                cudaStreamEndCapture(stream, &captured);
            cudaGraphDestroy(graph);
            throw;
        }
        return graph;
    });
    phase = [&ring, stream] {
        check_cuda(ring.launch(stream), "launch GPW phase");
    };
}
#endif

class GpwStage final : public cuda::Component {
    GpwStep* step_;
    ATV::gpw::Phase phase_;
    const char* name_;

  public:
    GpwStage(GpwStep& step, ATV::gpw::Phase phase, const char* name)
        : step_(&step), phase_(phase), name_(name) {}
    std::string name() const override { return name_; }
    void launch(const cuda::LaunchContext& context) override {
        if (context.at(phase_) && *step_)
            (*step_)();
    }
};
class GpwConverged final : public cuda::Criterion {
  public:
    ScfControl* device = nullptr;
    bool gate = false;
    std::string name() const override { return "gpw_converged"; }
    bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const cuda::LoopState&) override {
        return gate ? Verdict::Converged : Verdict::Continue;
    }
    DevicePolicy device_policy() const override {
        return
            [](Criterion& policy, BigInt, const cuda::Frame&,
               const cuda::Context& ctx, const DeviceVerdict*, Verdict* vote) {
                vote_gate<<<1, 1, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
                    static_cast<GpwConverged&>(policy).device, vote);
                check_cuda(cudaGetLastError(), "GPW criterion");
            };
    }
};

// A cold geometry boundary is required by the existing host AO/grid setup.
// Scientific density/orbital arrays stay under the device SCF's ownership.
cpu::Frame host_geometry(const cuda::Frame& device, cudaStream_t stream) {
    const int n = device.n_atoms();
    if (n > 0 && !device.atoms.atomic_number)
        throw std::invalid_argument(
            std::string("cuda::gpw::GpwDft: parent frame has no species "
                        "column; ")
            + atom_field_how_to("atomic_number"));
    if (n <= 0 || !device.atoms.x || !device.atoms.y || !device.atoms.z
        || !device.box)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: incomplete parent geometry");
    const pos_t* primary[3] = {device.atoms.x, device.atoms.y, device.atoms.z};
    const pos_t* correction[3] = {device.atoms.x_corr, device.atoms.y_corr,
                                  device.atoms.z_corr};
    if constexpr (kPositionCorrection)
        for (const auto* column : correction)
            if (!column)
                throw std::invalid_argument(
                    "cuda::gpw::GpwDft: missing position correction");
    cpu::Frame host(n);
    std::array<std::vector<pos_t>, 3> hi, lo;
    for (int d = 0; d < 3; ++d) {
        hi[d].resize(n);
        lo[d].assign(n, pos_t(0));
    }
    std::vector<int> types(n);
    geom_t cell[9];
    struct Transfers {
        cudaStream_t stream;
        bool pending = true;
        ~Transfers() {
            if (pending)
                cudaStreamSynchronize(stream);
        }
    } transfers{stream};
    for (int d = 0; d < 3; ++d) {
        check_cuda(cudaMemcpyAsync(hi[d].data(), primary[d], n * sizeof(pos_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H parent geometry");
        if constexpr (kPositionCorrection)
            check_cuda(cudaMemcpyAsync(lo[d].data(), correction[d],
                                       n * sizeof(pos_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "D2H parent geometry correction");
    }
    check_cuda(cudaMemcpyAsync(types.data(), device.atoms.atomic_number,
                               n * sizeof(int), cudaMemcpyDeviceToHost, stream),
               "D2H parent species");
    check_cuda(cudaMemcpyAsync(cell, device.box, sizeof(cell),
                               cudaMemcpyDeviceToHost, stream),
               "D2H parent cell");
    check_cuda(cudaStreamSynchronize(stream), "parent geometry fence");
    transfers.pending = false;
    auto x = host.span(kAtom_x), y = host.span(kAtom_y), z = host.span(kAtom_z);
    auto type = host.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i) {
        x[i] = load_position(hi[0].data(), lo[0].data(), i);
        y[i] = load_position(hi[1].data(), lo[1].data(), i);
        z[i] = load_position(hi[2].data(), lo[2].data(), i);
        type[i] = types[i];
    }
    Mat3 matrix;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            matrix(i, j) = cell[3 * i + j];
    host.box.set_cell(matrix);
    return host;
}
class ForceProfileRange {
    cudaStream_t stream_;
    bool active_ = false;

  public:
    explicit ForceProfileRange(cudaStream_t stream) : stream_(stream) {
        if (std::getenv("ATV_GPW_PROFILE_FORCE")) {
            check_cuda(cudaStreamSynchronize(stream_),
                       "force capture initial fence");
            check_cuda(cudaProfilerStart(), "start accepted force capture");
            active_ = true;
        }
    }
    ~ForceProfileRange() {
        if (active_) {
            cudaStreamSynchronize(stream_);
            cudaProfilerStop();
        }
    }
};

struct ScalarPublication {
    double energy;
    double virial[6];
};
__global__ void accumulate_scalars(SystemScalars* out, ScalarPublication value,
                                   bool stress) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out->energy += value.energy;
        if (stress)
            for (int k = 0; k < 6; ++k)
                out->stress[k] += value.virial[k];
    }
}
__global__ void publish_force(cuda::Frame target, const double* force,
                              const double* host_part, int n, double scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    add_force(target.atoms.fx, i,
              (force[3 * i] + (host_part ? host_part[3 * i] : 0)) * scale,
              target.force_fault);
    add_force(target.atoms.fy, i,
              (force[3 * i + 1] + (host_part ? host_part[3 * i + 1] : 0))
                  * scale,
              target.force_fault);
    add_force(target.atoms.fz, i,
              (force[3 * i + 2] + (host_part ? host_part[3 * i + 2] : 0))
                  * scale,
              target.force_fault);
}
void accumulate_host_forces(const std::vector<std::array<double, 3>>& force,
                            cuda::Frame& target, cudaStream_t stream) {
    std::vector<double> packed(3 * force.size());
    for (std::size_t i = 0; i < force.size(); ++i)
        for (int k = 0; k < 3; ++k)
            packed[3 * i + k] = force[i][k];
    struct Buffer {
        double* p = nullptr;
        cudaStream_t stream;
        ~Buffer() {
            cudaStreamSynchronize(stream);
            if (p)
                cudaFree(p);
        }
    } buffer{nullptr, stream};
    check_cuda(
        ATV::cuda::device_malloc(&buffer.p, packed.size() * sizeof(double)),
        "allocate host force publication");
    check_cuda(cudaMemcpyAsync(buffer.p, packed.data(),
                               packed.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "upload host force contribution");
    publish_force<<<(force.size() + 255) / 256, 256, 0, stream>>>(
        target, buffer.p, nullptr, static_cast<int>(force.size()),
        units::kHartreePerBohrInEvPerAngstrom);
    check_cuda(cudaGetLastError(), "publish host force contribution");
}
} // namespace

struct GpwLoopState {
    GpwStep ks_build, advance;
    ScfTrace* trace = nullptr;
    GpwStage ks_stage{ks_build, ATV::gpw::Phase::ks_build,
                      "gpw_ks_build_stage"};
    // The existing device operation fuses DIIS, eigen and density update.
    GpwStage eigen_stage{advance, ATV::gpw::Phase::diagonalize,
                         "gpw_diis_eigen_density_stage"};
    GpwConverged criterion;
    void clear() {
        criterion.device = nullptr;
        trace = nullptr;
        ks_build = {};
        advance = {};
    }
};

GpwDft::GpwDft(std::vector<cpu::gpw::Kind> species, double cutoff,
               cpu::xc::XCType functional, std::vector<double> subgrid_cutoffs)
    : kinds(std::move(species)), subgrid_cutoffs_ry(std::move(subgrid_cutoffs)),
      cutoff_ry(cutoff), xc(functional),
      ngrids(1 + static_cast<int>(subgrid_cutoffs_ry.size())),
      loop_(std::make_unique<GpwLoopState>()) {
    this->on(ATV::gpw::Phase::ks_build).add_ref(loop_->ks_stage);
    this->on(ATV::gpw::Phase::diagonalize).add_ref(loop_->eigen_stage);
    this->add_criterion_ref(loop_->criterion);
    cuda::Driver<ATV::gpw::Phase>::build();
}
GpwDft::GpwDft(std::vector<cpu::gpw::Kind> species, cpu::xc::XCType functional)
    : GpwDft(std::move(species), 280.0, functional) {
    ngrids = 4;
}

GpwDft::~GpwDft() {
    try {
        release_backend_();
    } catch (...) {
    }
}
GpwDft::GpwDft(GpwDft&& other)
    : cuda::Driver<ATV::gpw::Phase>(std::move(other)),
      kinds(std::move(other.kinds)),
      subgrid_cutoffs_ry(other.subgrid_cutoffs_ry), cutoff_ry(other.cutoff_ry),
      xc(other.xc), ngrids(other.ngrids), rel_cutoff(other.rel_cutoff),
      progression_factor(other.progression_factor),
      commensurate(other.commensurate), n_occ(other.n_occ),
      n_alpha(other.n_alpha), n_beta(other.n_beta), max_iter(other.max_iter),
      tol(other.tol), residual_tol(other.residual_tol),
      eps_default(other.eps_default), mix(other.mix),
      diis_depth(other.diis_depth), lindep_threshold(other.lindep_threshold),
      level_shift(other.level_shift), nonperiodic(other.nonperiodic),
      local_pp_on_grid(other.local_pp_on_grid), use_ot(other.use_ot),
      k_mesh{other.k_mesh[0], other.k_mesh[1], other.k_mesh[2]},
      k_points(std::move(other.k_points)),
      k_point_weights(std::move(other.k_point_weights)),
      k_time_reversal(other.k_time_reversal),
      k_gamma_centered(other.k_gamma_centered),
      stress_strain_h(other.stress_strain_h), stress_axes(other.stress_axes),
      cell_{other.cell_[0], other.cell_[1], other.cell_[2]},
      result_(std::move(other.result_)), built_(other.built_),
      loop_(std::move(other.loop_)) {
    other.built_ = false;
    other.result_ = GpwResult{};
}
void GpwDft::release_backend_() {
    if (!this->backend_)
        return;
    std::exception_ptr failure;
    try {
        this->backend_->sync();
        this->backend_->destroy_components();
    } catch (...) {
        failure = std::current_exception();
    }
    try {
        this->backend_->shutdown();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    this->backend_.reset();
    this->built_plugins_.clear();
    if (failure)
        std::rethrow_exception(failure);
}
void GpwDft::drive_stages_(cuda::Context& ctx, cuda::Frame& frame, int budget) {
    struct Restore {
        cuda::Context& ctx;
        cuda::LoopServices saved;
        GpwLoopState& loop;
        ~Restore() {
            ctx.loop = saved;
            loop.clear();
        }
    } restore{ctx, ctx.loop, *loop_};
    status_.reset();
    metrics_ = ConvergenceMetrics{};
    loop_->criterion.gate = false;
    ctx.loop.status = &status_;
    ctx.loop.metrics = &metrics_;
    const int cap = budget < 0 ? max_iter : std::min(budget, max_iter);
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    DeviceBuf state, slots, records;
    ScfControl host{};
    host.previous = std::numeric_limits<double>::quiet_NaN();
    check_cuda(ATV::cuda::device_malloc(&state.p, sizeof(host)),
               "allocate SCF control");
    auto* device = state.as<ScfControl>();
    loop_->criterion.device = device;
    check_cuda(cudaMemcpyAsync(device, &host, sizeof(host),
                               cudaMemcpyHostToDevice, stream),
               "initialize SCF control");
    bool resident = true;
    // Extra phase components can request a host stop or publish side effects.
    // They must run exactly once per completed iteration.
    for (const auto& slot : this->plan_.slots)
        for (const auto& entry : slot.ops)
            if (entry.component != &loop_->ks_stage
                && entry.component != &loop_->eigen_stage)
                resident = false;
    std::vector<DeviceVerdict::Contribution> votes;
    for (auto* policy : criteria_) {
        resident &= policy->device_policy() != nullptr;
        votes.push_back(
            {Verdict::Continue, policy->contributes_to_convergence()});
    }
    if (resident)
        slots.upload(votes, stream, "initialize criterion votes");
    if (cap > 0 && std::getenv("ATV_GPW_CUDA_TRACE")) {
        check_cuda(ATV::cuda::device_malloc(&records.p, sizeof(ScfTrace) * cap),
                   "allocate SCF trace");
        loop_->trace = records.as<ScfTrace>();
    }
#ifndef ATV_GPU_HIP
    GraphRing ks_graph, advance_graph;
    if (resident && cap > 0) {
        capture_phase(ks_graph, loop_->ks_build, device, false, stream);
        capture_phase(advance_graph, loop_->advance, device, true, stream);
    }
#endif
    auto retrieve = [&] {
        check_cuda(cudaMemcpyAsync(&host, device, sizeof(host),
                                   cudaMemcpyDeviceToHost, stream),
                   "retrieve SCF control");
        check_cuda(cudaStreamSynchronize(stream), "sync SCF control");
        if (host.status.error == DeviceVerdict::undeclared_convergence)
            throw std::logic_error("Criterion returned Converged without "
                                   "declaring contributes_to_convergence()");
        if (host.status.error)
            throw std::runtime_error("GPW eigensolver info="
                                     + std::to_string(host.status.error));
        metrics_ = host.status.metrics;
    };
    const bool owned = this->backend_ && &this->backend_->context() == &ctx
                       && &this->backend_->frame() == &frame;
    result_.iters = 0;
    for (int iter = 0; iter < cap; ++iter) {
        mutable_outer_status().reset();
        if (owned)
            this->step_once(iter);
        else
            this->step_borrowed_(ctx, frame, iter);
        if (resident) {
            this->poll_device_criteria_(
                iter, frame, ctx, &device->status,
                slots.as<DeviceVerdict::Contribution>());
        } else {
            // Preserve the existing synchronous contract for host-only policies.
            retrieve();
            result_.iters = iter + 1;
            result_.e_total = host.previous;
            loop_->criterion.gate = host.retain;
            if (this->poll_criteria_(iter, frame, ctx) != Verdict::Continue)
                break;
        }
    }
    if (resident) {
        retrieve();
        const auto& decision = host.status;
        result_.iters = static_cast<int>(decision.completed);
        status_.stop_requested = decision.stop_requested;
        status_.converged = decision.verdict == Verdict::Converged;
        if (decision.reason_index >= 0)
            status_.reason = criteria_[decision.reason_index]->name();
    }
    if (loop_->trace) {
        std::vector<ScfTrace> rows(result_.iters);
        check_cuda(cudaMemcpyAsync(rows.data(), loop_->trace,
                                   rows.size() * sizeof(ScfTrace),
                                   cudaMemcpyDeviceToHost, stream),
                   "retrieve SCF trace");
        check_cuda(cudaStreamSynchronize(stream), "sync SCF trace");
        for (int i = 0; i < result_.iters; ++i) {
            const auto& r = rows[i];
            std::fprintf(
                stderr,
                "[cuda gpw scf %3d] E=%.10f  dE=%.3e  err_a=%.3e err_b=%.3e\n",
                i, r.energy, r.change, r.alpha, r.beta);
        }
    }
    result_.converged = this->converged();
}

GpwResult& GpwDft::solve_kpoints_(const GpwGeometry& geometry,
                                  GpwWorkspace& workspace, cuda::Context& ctx,
                                  cuda::Frame& frame, int budget) {
    const auto& cfg = *this;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const bool uks = cfg.is_uks();
    const int occ_alpha = uks ? cfg.n_alpha : cfg.n_occ;
    const int occ_beta = uks ? cfg.n_beta : 0;
    const double occupation = uks ? 1.0 : 2.0;
    if (cfg.max_iter == 0)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft multi-k SCF requires max_iter>0");
    if (cfg.diis_depth == 0)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft multi-k SCF requires diis_depth>0");
    const auto& atoms = geometry.atoms;
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const auto* mimg = geometry.ao.mimg;
    const int nb = geometry.ao.nb();
    if (nb < 1)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft::run: empty AO basis (multi-k)");

    const auto& kpts = geometry.kpoints;
    const int nk = static_cast<int>(kpts.size());
    if (nk < 1)
        throw std::runtime_error(
            "cuda::gpw::GpwDft: multi-k sampling produced zero k-points");

    std::vector<double> weights(static_cast<std::size_t>(nk));
    for (int ik = 0; ik < nk; ++ik)
        weights[static_cast<std::size_t>(ik)] =
            kpts[static_cast<std::size_t>(ik)].weight;

    // Phased analytic STVnl on device (cuda-gpw-kpoint-device-stvnl). D2H for
    // host Löwdin orth / energy ctrace residual; H0 uploaded to integrate.
    std::vector<double> k_frac_flat(static_cast<std::size_t>(nk) * 3);
    for (int ik = 0; ik < nk; ++ik) {
        k_frac_flat[static_cast<std::size_t>(ik) * 3 + 0] =
            kpts[static_cast<std::size_t>(ik)].frac[0];
        k_frac_flat[static_cast<std::size_t>(ik) * 3 + 1] =
            kpts[static_cast<std::size_t>(ik)].frac[1];
        k_frac_flat[static_cast<std::size_t>(ik) * 3 + 2] =
            kpts[static_cast<std::size_t>(ik)].frac[2];
    }
    KpointStvnlDevice stvnl;
    // Geometry setup shares the execution owner's stream.
    stvnl.compute(stream, basis, radii, atoms, cfg.cell_, mimg, kBuildScreen,
                  k_frac_flat.data(), nk);
    std::vector<Cplx> S_flat(static_cast<std::size_t>(nk)
                             * static_cast<std::size_t>(nb)
                             * static_cast<std::size_t>(nb));
    std::vector<Cplx> T_flat(S_flat.size());
    std::vector<Cplx> Vnl_flat(S_flat.size());
    stvnl.download_S(S_flat.data());
    stvnl.download_T(T_flat.data());
    stvnl.download_Vnl(Vnl_flat.data());
    std::vector<CplxMatrix> S_k(static_cast<std::size_t>(nk));
    std::vector<CplxMatrix> T_k(static_cast<std::size_t>(nk));
    std::vector<CplxMatrix> Vnl_k(static_cast<std::size_t>(nk));
    for (int ik = 0; ik < nk; ++ik) {
        S_k[static_cast<std::size_t>(ik)] = xt::zeros<Cplx>({nb, nb});
        T_k[static_cast<std::size_t>(ik)] = xt::zeros<Cplx>({nb, nb});
        Vnl_k[static_cast<std::size_t>(ik)] = xt::zeros<Cplx>({nb, nb});
        for (int u = 0; u < nb; ++u)
            for (int t = 0; t < nb; ++t) {
                const std::size_t idx = static_cast<std::size_t>(ik) * nb * nb
                                        + static_cast<std::size_t>(u) * nb
                                        + static_cast<std::size_t>(t);
                S_k[static_cast<std::size_t>(ik)](u, t) = S_flat[idx];
                T_k[static_cast<std::size_t>(ik)](u, t) = T_flat[idx];
                Vnl_k[static_cast<std::size_t>(ik)](u, t) = Vnl_flat[idx];
            }
    }

    std::vector<KOrth> orth;
    orth.reserve(static_cast<std::size_t>(nk));
    for (int ik = 0; ik < nk; ++ik) {
        orth.emplace_back(S_k[static_cast<std::size_t>(ik)],
                          cfg.lindep_threshold);
        const int m = static_cast<int>(orth.back().X.shape(1));
        const int occ_max = std::max(occ_alpha, occ_beta);
        if (occ_max > m)
            throw std::runtime_error(
                "cuda::gpw::GpwDft multi-k: spin occupation="
                + std::to_string(occ_max) + " exceeds the " + std::to_string(m)
                + " independent basis directions at k #" + std::to_string(ik));
    }

    const auto& grid = geometry.grid;
    const auto& mg = geometry.product_grid;
    const bool use_mg = !mg.levels.empty();
    const auto& kbg = geometry.kbg;
    const auto npts = grid.npts();
    const size_t bytes = static_cast<size_t>(npts) * sizeof(double);
    const auto nn = static_cast<std::size_t>(nb) * nb;
    const auto ncells = static_cast<int>(geometry.products.cells.size());
    const auto stack_size = static_cast<std::size_t>(ncells) * nn;

    const std::vector<double> n_ion = ionic_density(grid, atoms, true);
    double e_self = 0.0;
    for (const auto& a : atoms)
        e_self += core_self_energy(a);
    const double e_overlap =
        cpu::gpw::internal::core_overlap_energy(atoms, cfg.cell_, true);
    const std::vector<double> v_locsr = local_pp_grid(grid, atoms, true);
    DeviceKsBuffers dev;
    dev.alloc_grids(npts);
    check_cuda(cudaMemcpyAsync(dev.d_n_ion, n_ion.data(), bytes,
                               cudaMemcpyHostToDevice, stream),
               "H2D n_ion multi-k");
    check_cuda(cudaMemcpyAsync(dev.d_v_loc, v_locsr.data(), bytes,
                               cudaMemcpyHostToDevice, stream),
               "H2D v_loc multi-k");

    // Device geometry is scoped to this solve. Mutable P and H remain in the
    // common k-point DIIS workspace, with a real density stack for multigrid.
    std::unique_ptr<const DeviceProductTables> product_tables;
    DeviceBuf d_phases, d_stack, d_product_h;
    ProductWeightPackDevice pack;
    std::unique_ptr<ProductMultigridWorkspace> ks_mg;
    std::unique_ptr<KsChainDevice> ks_sg;
    DeviceBuf d_rho, d_rho_beta;
    std::unique_ptr<const KpointBasisDevice> device_basis;
    KpointCollocateDevice kcoll;
    KpointIntegrateDevice kint;
    if (use_mg) {
        product_tables = std::make_unique<const DeviceProductTables>(
            geometry.products, /*bloch=*/true, stream);
        pack.build(stream, nb, product_tables->prims.as<DevicePrimRef>(),
                   product_tables->contribs.as<DevicePrimContrib>(), ncells);
        ks_mg = std::make_unique<ProductMultigridWorkspace>(
            mg, *product_tables, cfg.eps_default, stream);
        std::vector<double2> phases;
        phases.reserve(static_cast<std::size_t>(nk) * ncells);
        for (const auto& row : geometry.bloch_cell_phases)
            for (const auto phase : row)
                phases.push_back(make_double2(phase.real(), phase.imag()));
        d_phases.upload(phases, stream, "upload product Bloch phases");
        check_cuda(
            ATV::cuda::device_malloc(&d_stack.p, stack_size * sizeof(double)),
            "allocate Bloch product density stack");
        check_cuda(
            ATV::cuda::device_malloc(&d_product_h.p, nn * sizeof(double2)),
            "allocate Bloch product Hamiltonian");
    } else {
        check_cuda(ATV::cuda::device_malloc(&d_rho.p, bytes),
                   "malloc d_rho multi-k");
        if (uks)
            check_cuda(ATV::cuda::device_malloc(&d_rho_beta.p, bytes),
                       "malloc d_rho_beta multi-k");
        device_basis = std::make_unique<const KpointBasisDevice>(stream, kbg);
        kcoll.build(*device_basis);
        ks_sg = std::make_unique<KsChainDevice>(to_coll(grid), stream);
        kint.build(*device_basis);
        for (int ik = 0; ik < nk; ++ik) {
            const CplxMatrix H0k = T_k[ik] + Vnl_k[ik];
            kint.upload_H0(ik, H0k.data());
        }
        check_cuda(cudaStreamSynchronize(stream), "sync multi-k chi/H0 H2D");
    }
    const cpu::xc::XCType kxc = to_ks_xc(cfg.xc);
    if (uks && ks_sg)
        ks_sg->prepare_uks(kxc);

    // The evolving density and Pulay history stay on device for each spin.
    int max_m = 0;
    for (int ik = 0; ik < nk; ++ik)
        max_m = std::max(
            max_m,
            static_cast<int>(orth[static_cast<std::size_t>(ik)].X.shape(1)));
    KpointDiisEigenDevice kdiis, kdiis_beta;
    kdiis.build(stream, nk, nb, max_m, cfg.diis_depth, occ_alpha, occupation,
                weights);
    if (uks)
        kdiis_beta.build(stream, nk, nb, max_m, cfg.diis_depth, occ_beta,
                         occupation, weights);
    for (int ik = 0; ik < nk; ++ik) {
        const int mk =
            static_cast<int>(orth[static_cast<std::size_t>(ik)].X.shape(1));
        kdiis.upload_SX_k(ik, S_k[static_cast<std::size_t>(ik)].data(),
                          orth[static_cast<std::size_t>(ik)].X.data(), mk);
        const auto k = static_cast<std::size_t>(ik);
        const CplxMatrix H0k = T_k[k] + Vnl_k[k];
        const auto C0k =
            std::get<1>(cpu::gpw::internal::diagonalize_k(H0k, orth[k]));
        const auto initial_density =
            density_from_fixed_k(C0k, occ_alpha, occupation);
        kdiis.upload_P_k(ik, initial_density.data());
        if (uks) {
            kdiis_beta.upload_SX_k(ik, S_k[k].data(), orth[k].X.data(), mk);
            const auto beta_density =
                density_from_fixed_k(C0k, occ_beta, occupation);
            kdiis_beta.upload_P_k(ik, beta_density.data());
        }
    }

    auto assemble_Hk = [&](int ik, const double* d_veff) -> const void* {
        if (use_mg) {
            constexpr int block = 256;
            const auto* h0 =
                static_cast<const double2*>(stvnl.d_H0()) + ik * nn;
            const auto* phases =
                d_phases.as<double2>() + static_cast<std::size_t>(ik) * ncells;
            assemble_product_h<<<(nn + block - 1) / block, block, 0, stream>>>(
                pack.d_V(), phases, h0, nb, ncells, d_product_h.as<double2>());
            check_cuda(cudaGetLastError(),
                       "assemble Bloch product Hamiltonian");
            return d_product_h.p;
        }
        kint.integrate(d_veff, kbg.weight, ik);
        kint.assemble_H(ik);
        return kint.d_H();
    };

    GpwResult& res = result_;
    res.n_kpts = nk;
    res.n_kpts_local = nk;

    // Geometry-fixed T_k / Vnl_k on device (CM) for mid-SCF Re⟨P,M⟩ (no P D2H).
    std::vector<DeviceBuf> t_k_bufs(static_cast<std::size_t>(nk));
    std::vector<DeviceBuf> vnl_k_bufs(static_cast<std::size_t>(nk));
    std::vector<double*> d_T_k(static_cast<std::size_t>(nk), nullptr);
    std::vector<double*> d_Vnl_k(static_cast<std::size_t>(nk), nullptr);
    EnergyWorkspace energies(stream);
    auto upload_rm_to_cm = [&](const CplxMatrix& M, double* d_cm) {
        std::vector<Cplx> cm(static_cast<std::size_t>(nb)
                             * static_cast<std::size_t>(nb));
        for (int j = 0; j < nb; ++j)
            for (int i = 0; i < nb; ++i)
                cm[static_cast<std::size_t>(j) * nb
                   + static_cast<std::size_t>(i)] = M(i, j);
        check_cuda(cudaMemcpyAsync(d_cm, cm.data(),
                                   static_cast<size_t>(nb) * nb * sizeof(Cplx),
                                   cudaMemcpyHostToDevice, stream),
                   "H2D T/Vnl cm setup");
    };
    for (int ik = 0; ik < nk; ++ik) {
        check_cuda(ATV::cuda::device_malloc(
                       &t_k_bufs[static_cast<std::size_t>(ik)].p,
                       static_cast<size_t>(nb) * nb * sizeof(Cplx)),
                   "malloc d_T_k");
        check_cuda(ATV::cuda::device_malloc(
                       &vnl_k_bufs[static_cast<std::size_t>(ik)].p,
                       static_cast<size_t>(nb) * nb * sizeof(Cplx)),
                   "malloc d_Vnl_k");
        d_T_k[static_cast<std::size_t>(ik)] =
            t_k_bufs[static_cast<std::size_t>(ik)].as<double>();
        d_Vnl_k[static_cast<std::size_t>(ik)] =
            vnl_k_bufs[static_cast<std::size_t>(ik)].as<double>();
        upload_rm_to_cm(T_k[static_cast<std::size_t>(ik)],
                        d_T_k[static_cast<std::size_t>(ik)]);
        upload_rm_to_cm(Vnl_k[static_cast<std::size_t>(ik)],
                        d_Vnl_k[static_cast<std::size_t>(ik)]);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync T/Vnl k setup H2D");

    auto collocate_spin = [&](const KpointDiisEigenDevice& spin, double* rho) {
        kcoll.zero_rho(rho);
        for (int ik = 0; ik < nk; ++ik)
            kcoll.collocate_k_device_cm(ik, spin.d_P(ik), weights[ik], rho);
    };

    auto build_k_energy = [&](bool store_grids) {
        KsEnergyView e;
        if (use_mg) {
            constexpr int block = 256;
            check_cuda(cudaMemsetAsync(d_stack.p, 0,
                                       stack_size * sizeof(double), stream),
                       "zero Bloch product density");
            for (int ik = 0; ik < nk; ++ik) {
                const auto* phases = d_phases.as<double2>()
                                     + static_cast<std::size_t>(ik) * ncells;
                accumulate_product_density<<<(stack_size + block - 1) / block,
                                             block, 0, stream>>>(
                    static_cast<const double2*>(kdiis.d_P(ik)), phases,
                    static_cast<int>(nn), stack_size, weights[ik],
                    d_stack.as<double>());
                check_cuda(cudaGetLastError(),
                           "accumulate Bloch product density");
            }
            e = ks_mg->run(pack, d_stack.as<double>(), dev.d_n_ion, dev.d_v_loc,
                           cfg.eps_default * kProductMassMargin, kxc);
        } else {
            collocate_spin(kdiis, d_rho.as<double>());
            if (uks) {
                collocate_spin(kdiis_beta, d_rho_beta.as<double>());
                e = ks_sg->run_uks_from_rho(d_rho.as<double>(),
                                            d_rho_beta.as<double>(),
                                            dev.d_n_ion, dev.d_v_loc, kxc);
            } else {
                e = ks_sg->run_from_rho(d_rho.as<double>(), dev.d_n_ion,
                                        dev.d_v_loc, nullptr, 0, nullptr, kxc);
            }
        }

        const auto& fine = use_mg ? ks_mg->fine_chain() : *ks_sg;
        if (store_grids) {
            auto download_grid = [&](const double* field,
                                     std::vector<double>& host) {
                host.resize(static_cast<std::size_t>(npts));
                check_cuda(cudaMemcpyAsync(host.data(), field, bytes,
                                           cudaMemcpyDeviceToHost, stream),
                           "download final multi-k KS field");
            };
            download_grid(fine.d_v_es(), workspace.v_es);
            if (uks) {
                download_grid(fine.d_veff(), workspace.veff_a);
                download_grid(fine.d_veff_b(), workspace.veff_b);
            } else {
                download_grid(fine.d_veff(), workspace.veff);
            }
            check_cuda(cudaStreamSynchronize(stream),
                       "sync multi-k final grids");
        }

        auto* energy = energies.begin();
        auto build_spin_h = [&](KpointDiisEigenDevice& spin,
                                const double* veff) {
            for (int ik = 0; ik < nk; ++ik) {
                spin.ingest_H_k_device_rm(ik, assemble_Hk(ik, veff));
                const auto* density = static_cast<const double*>(spin.d_P(ik));
                re_dot_cm_kernel<<<1, 256, 0, stream>>>(
                    density, d_T_k[ik], nb * nb, weights[ik], &energy->kinetic);
                re_dot_cm_kernel<<<1, 256, 0, stream>>>(density, d_Vnl_k[ik],
                                                        nb * nb, weights[ik],
                                                        &energy->potential);
                check_cuda(cudaGetLastError(), "weighted Bloch contractions");
            }
        };
        build_spin_h(kdiis, fine.d_veff());
        if (uks)
            build_spin_h(kdiis_beta, fine.d_veff_b());
        energies.finish(e, e_self, e_overlap);
    };

    auto store_spin = [&](const KpointDiisEigenDevice& spin, int n_occ,
                          const double* veff, auto& eps_k, auto& C_k,
                          auto& C_occ_k, auto& P_k, auto& accepted_P_k) {
        eps_k.resize(nk);
        C_k.resize(nk);
        C_occ_k.resize(nk);
        P_k.resize(nk);
        if (res.converged)
            accepted_P_k.resize(nk);
        for (int ik = 0; ik < nk; ++ik) {
            CplxMatrix Hfull = xt::zeros<Cplx>({nb, nb});
            check_cuda(cudaMemcpyAsync(Hfull.data(), assemble_Hk(ik, veff),
                                       nn * sizeof(Cplx),
                                       cudaMemcpyDeviceToHost, stream),
                       "download final Bloch H");
            check_cuda(cudaStreamSynchronize(stream), "sync final Bloch H");
            auto [eps, C] = cpu::gpw::internal::diagonalize_k(
                Hfull, orth[static_cast<std::size_t>(ik)]);
            eps_k[ik] = std::move(eps);
            C_k[ik] = C;
            std::vector<Cplx> occ(static_cast<std::size_t>(nb)
                                  * static_cast<std::size_t>(n_occ));
            for (int mu = 0; mu < nb; ++mu)
                for (int o = 0; o < n_occ; ++o)
                    occ[static_cast<std::size_t>(mu) * n_occ
                        + static_cast<std::size_t>(o)] = C(mu, o);
            C_occ_k[ik] = std::move(occ);
            P_k[ik] = density_from_fixed_k(C, n_occ, occupation);
            if (res.converged) {
                auto& density = accepted_P_k[ik];
                density.resize({static_cast<std::size_t>(nb),
                                static_cast<std::size_t>(nb)});
                spin.download_P_k(ik, density.data());
            }
        }
    };

    loop_->ks_build = [&]() {
        build_k_energy(false);
        const double* a = kdiis.residual_from_device();
        const double* b = uks ? kdiis_beta.residual_from_device() : nullptr;
        energies.check(loop_->criterion.device, a, b, tol, residual_tol, false,
                       loop_->trace);
    };
    loop_->advance = [&]() {
        kdiis.advance(loop_->criterion.device);
        if (uks)
            kdiis_beta.advance(loop_->criterion.device);
    };
    drive_stages_(ctx, frame, budget);

    // Final KS at the accepted density. Derivatives borrow these fields and
    // densities from the workspace, while the result carries the band payload.
    build_k_energy(true);
    res.e_total = energies.download(res);
    const auto& fine = use_mg ? ks_mg->fine_chain() : *ks_sg;
    res.k_frac.clear();
    for (const auto& kp : kpts)
        res.k_frac.push_back({kp.frac[0], kp.frac[1], kp.frac[2]});
    res.k_weights = weights;
    res.n_elec_occ = occupation * (occ_alpha + occ_beta);
    store_spin(kdiis, occ_alpha, fine.d_veff(), res.eps_k, res.C_k, res.C_occ_k,
               res.P_k, workspace.accepted_P_k);
    if (uks)
        store_spin(kdiis_beta, occ_beta, fine.d_veff_b(), res.eps_k_beta,
                   res.C_k_beta, res.C_occ_k_beta, res.P_k_beta,
                   workspace.accepted_P_k_beta);
    return res;
}

void GpwDft::validate_slice_() const {
    if (!loop_)
        throw std::logic_error(
            "cuda::gpw::GpwDft: moved-from method has no loop");
    if (!(residual_tol > 0) || !std::isfinite(residual_tol))
        throw std::invalid_argument("cuda::gpw::GpwDft: residual_tol must be "
                                    "finite and positive [Hartree]");
    cpu::gpw::require_gpw_xc(xc);
#if !defined(ATV_HAS_PW)
    if (cpu::xc::is_pbe_family(xc))
        throw std::invalid_argument("cuda::gpw::GpwDft: PBE-family XC requires "
                                    "ATV_BUILD_PW (shared device XC)");
#endif
    if (is_uks()) {
        if (n_alpha < 0 || n_beta < 0)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft: n_alpha and n_beta must be >= 0");
        if (n_alpha + n_beta < 1)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft: UKS requires n_alpha+n_beta >= 1");
        if (ngrids > 1)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft: collinear UKS requires ngrids=1; "
                "use cpu::gpw::GpwDft for multigrid UKS");
    } else if (n_occ < 1) {
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: n_occ must be >= 1 for closed-shell RKS (got "
            + std::to_string(n_occ)
            + "), or set n_alpha/n_beta for collinear UKS");
    }
    if (nonperiodic)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: nonperiodic (Martyna–Tuckerman) Poisson has no "
            "device path yet — set nonperiodic=false or use cpu::gpw::GpwDft.");
    if (use_ot)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: OT minimizer is not on the first CUDA product "
            "slice — set use_ot=false (DIIS) or use cpu::gpw::GpwDft.");
    if (ngrids < 1)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: ngrids must be >= 1 (got "
            + std::to_string(ngrids) + ")");
    if (ngrids > 1 && !std::isfinite(rel_cutoff))
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: multigrid requires finite rel_cutoff [Ry]");
    cpu::gpw::internal::validate_k_sampling(k_mesh, k_points, k_point_weights,
                                            k_gamma_centered);
    if (xc != cpu::xc::XCType::PADE && !cpu::xc::is_pbe_family(xc))
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: only Padé LDA and the PBE family have "
            "device "
            "KS paths. Use cpu::gpw::GpwDft for other functionals.");
    if (!local_pp_on_grid)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: local_pp_on_grid=false (analytic local SR) is "
            "not on the first device slice — set local_pp_on_grid=true.");
    if (!(cutoff_ry > 0.0))
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: cutoff_ry must be > 0 [Ry]");
    if (!(tol > 0.0))
        throw std::invalid_argument("cuda::gpw::GpwDft: tol must be > 0");
    if (max_iter < 0)
        throw std::invalid_argument("cuda::gpw::GpwDft: max_iter must be >= 0");
    if (diis_depth < 0)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: diis_depth must be >= 0");
    for (int d = 0; d < 3; ++d)
        if (!(cell_[d] > 0.0))
            throw std::invalid_argument(
                "cuda::gpw::GpwDft: periodic cell edge " + std::to_string(d)
                + " must be > 0 Bohr (got " + std::to_string(cell_[d]) + ")");
}

namespace {

std::vector<GpwAtom> atoms_from_frame(const GpwDft& m,
                                      const cpu::Frame& frame) {
    const int n = frame.nlocal();
    if (n < 1)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: empty Frame (nothing to solve) — fill "
            "kAtom_x/y/z and kAtom_atomic_number (Z) first");
    const int* sp_type = frame.span(kAtom_atomic_number);
    const StorageReal* sp_x = frame.span(kAtom_x);
    const StorageReal* sp_y = frame.span(kAtom_y);
    const StorageReal* sp_z = frame.span(kAtom_z);
    std::vector<GpwAtom> atoms;
    atoms.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int z = sp_type[i];
        const cpu::gpw::Kind* kind = nullptr;
        for (const cpu::gpw::Kind& k : m.kinds)
            if (static_cast<int>(k.element) == z) {
                kind = &k;
                break;
            }
        if (kind == nullptr)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft: atom " + std::to_string(i)
                + " has Z=" + std::to_string(z)
                + " but no Kind is configured — add "
                  "kinds.push_back({element, GaussianBasis(...), "
                  "GthPotential(...)})");
        const double pos[3] = {
            static_cast<double>(sp_x[i]) * units::kAngstromInBohr,
            static_cast<double>(sp_y[i]) * units::kAngstromInBohr,
            static_cast<double>(sp_z[i]) * units::kAngstromInBohr};
        atoms.emplace_back(pos, kind->basis, kind->pot, z);
    }
    return atoms;
}

void fill_closed_shell_occ(GpwDft& m, const std::vector<GpwAtom>& atoms) {
    if (m.is_uks() || m.n_occ != 0)
        return;
    double z_val = 0.0;
    for (const GpwAtom& a : atoms)
        z_val += a.z_val;
    const long n_elec = std::lround(z_val);
    if (n_elec % 2 != 0)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft::build: closed-shell RKS needs an even valence "
            "electron count, but the Frame carries "
            + std::to_string(n_elec)
            + " — set n_alpha/n_beta for UKS, or n_occ explicitly");
    m.n_occ = static_cast<int>(n_elec / 2);
}

} // namespace

std::vector<GpwDft::GpwAtom> GpwDft::prepare_(const cpu::Frame& frame) {
    const auto edges = cpu::gpw::internal::cell_from_box(frame.box);
    for (int d = 0; d < 3; ++d)
        cell_[d] = edges[d];
    auto atoms = atoms_from_frame(*this, frame);
    fill_closed_shell_occ(*this, atoms);
    validate_slice_();
    return atoms;
}
GpwDft::GpwGeometry
GpwDft::assemble_geometry_(std::vector<GpwAtom> atoms) const {
    const bool kpath = uses_kpath();
    using cpu::gpw::internal::GpwGridTables;
    auto tables = GpwGridTables::none;
    if (ngrids > 1)
        tables = GpwGridTables::products;
    else if (!kpath)
        tables = GpwGridTables::compact_and_products;
    GpwGeometry geometry(std::move(atoms), {cell_[0], cell_[1], cell_[2]},
                         cutoff_ry, eps_default, !nonperiodic, tables, ngrids,
                         ngrids == 1 ? cutoff_ry : rel_cutoff,
                         progression_factor, subgrid_cutoffs_ry, commensurate);
    if (kpath)
        geometry.assemble_bloch_grid(cpu::gpw::internal::sample_kpoints(
                                         k_mesh, k_time_reversal, k_points,
                                         k_point_weights, k_gamma_centered),
                                     eps_default);
    return geometry;
}

void GpwDft::build(const cpu::Frame& reference) {
    if (ATV::units::needs_conversion(reference, "electronic")) {
        auto native = ATV::units::convert(reference, "electronic");
        build(native);
        return;
    }
    prepare_(reference);
    built_ = true;
}

GpwResult& GpwDft::standalone_(const cpu::Frame& geometry,
                               const RealMatrix* guess_C,
                               const RealMatrix* guess_P,
                               const RealMatrix* guess_P_beta,
                               std::vector<std::array<double, 3>>* force,
                               std::array<double, 6>* stress) {
    if (ATV::units::needs_conversion(geometry, "electronic")) {
        auto native = ATV::units::convert(geometry, "electronic");
        return standalone_(native, guess_C, guess_P, guess_P_beta, force,
                           stress);
    }
    if (stress)
        cpu::gpw::internal::validate_stress_probe(stress_strain_h, stress_axes,
                                                  "cuda::gpw::GpwDft::stress");
    if (!built_)
        throw std::logic_error(
            "cuda::gpw::GpwDft::run called before build(frame) — validate the "
            "configuration first");
    if (this->borrowed_backend_)
        throw std::logic_error(
            "cuda::gpw::GpwDft: standalone entry while mounted on a parent");
    const auto assembly = assemble_geometry_(prepare_(geometry));
    GpwWorkspace workspace;
    cuda::Driver<ATV::gpw::Phase>::build();
    cpu::Frame scratch(geometry);
    try {
        this->setup_pass(scratch);
        auto& ctx = this->backend_->context();
        const bool resident =
            force && !is_uks() && ngrids == 1 && !uses_kpath();
        solve_(assembly, workspace, guess_C, guess_P, guess_P_beta, ctx,
               this->backend_->frame(), max_iter, resident ? force : nullptr);
        if ((force || stress) && !result_.converged)
            throw std::runtime_error(
                "cuda::gpw::GpwDft: derivative requires a converged SCF — "
                "raise max_iter or adjust solver settings");
        if (force && !resident)
            *force = forces_from_state_(assembly, result_, workspace,
                                        static_cast<cudaStream_t>(ctx.stream));
        if (stress) {
            *stress = stress_from_state_(assembly, result_, workspace);
            for (auto& entry : *stress)
                entry *= units::kHartreePerBohr3InEvPerAngstrom3;
        }
        release_backend_();
    } catch (...) {
        loop_->clear();
        try {
            release_backend_();
        } catch (...) {
        }
        throw;
    }
    return result_;
}
GpwResult& GpwDft::run(const cpu::Frame& frame, const RealMatrix* guess_C,
                       const RealMatrix* guess_P,
                       const RealMatrix* guess_P_beta) {
    return standalone_(frame, guess_C, guess_P, guess_P_beta, nullptr, nullptr);
}
GpwResult& GpwDft::run(cpu::Frame& frame, const RealMatrix* guess_C,
                       const RealMatrix* guess_P,
                       const RealMatrix* guess_P_beta) {
    if (ATV::units::needs_conversion(frame, "electronic"))
        return ATV::units::evaluate_in(
            frame, "electronic", [&](cpu::Frame& native) -> GpwResult& {
                return run(native, guess_C, guess_P, guess_P_beta);
            });
    standalone_(frame, guess_C, guess_P, guess_P_beta, nullptr, nullptr);
    frame.meta.get(kEnergy) = result_.e_total * units::kHartreeInEv;
    return result_;
}
GpwResult& GpwDft::forces(cpu::Frame& frame) {
    if (ATV::units::needs_conversion(frame, "electronic"))
        return ATV::units::evaluate_in(
            frame, "electronic",
            [&](cpu::Frame& native) -> GpwResult& { return forces(native); });
    std::vector<std::array<double, 3>> force;
    standalone_(frame, nullptr, nullptr, nullptr, &force, nullptr);
    auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
         fz = frame.span(kAtom_fz);
    for (int i = 0; i < frame.nlocal(); ++i) {
        fx[i] = force[i][0] * units::kHartreePerBohrInEvPerAngstrom;
        fy[i] = force[i][1] * units::kHartreePerBohrInEvPerAngstrom;
        fz[i] = force[i][2] * units::kHartreePerBohrInEvPerAngstrom;
    }
    frame.meta.get(kEnergy) = result_.e_total * units::kHartreeInEv;
    return result_;
}
std::array<double, 6> GpwDft::stress(cpu::Frame& frame) {
    if (ATV::units::needs_conversion(frame, "electronic")) {
        const auto source = ATV::units::PhysicalUnits::from_style(
            ATV::units::frame_profile(frame),
            ATV::units::reduced_reference(frame));
        const auto e = ATV::units::PhysicalUnits::from_style("electronic");
        auto result = ATV::units::evaluate_in(
            frame, "electronic",
            [&](cpu::Frame& native) { return stress(native); });
        const ATV::units::Conversion scale(
            e.energy() / (e.length() * e.length() * e.length()),
            source.pressure());
        for (auto& v : result)
            v = scale(v);
        return result;
    }
    std::array<double, 6> sigma{};
    standalone_(frame, nullptr, nullptr, nullptr, nullptr, &sigma);
    frame.meta.get(kEnergy) = result_.e_total * units::kHartreeInEv;
    auto& virial = frame.meta.get(kStress);
    for (std::size_t k = 0; k < 6; ++k)
        virial[k] = sigma[k] * frame.box.volume();
    if (ATV::units::has_frame_units(frame)) {
        const auto source = ATV::units::PhysicalUnits::from_style(
            ATV::units::frame_profile(frame),
            ATV::units::reduced_reference(frame));
        const auto native = ATV::units::PhysicalUnits::from_style("electronic");
        const ATV::units::Conversion pressure(native.pressure(),
                                              source.pressure());
        for (auto& value : sigma)
            value = pressure(value);
    }
    return sigma;
}
void GpwDft::build_on(cuda::Context& ctx, cuda::Frame& frame) {
    if (!loop_)
        throw std::logic_error(
            "cuda::gpw::GpwDft: moved-from method has no loop");
    this->build_borrowed_(ctx, frame);
}
void GpwDft::destroy_on(cuda::Context& ctx, cuda::Frame& frame) {
    if (loop_)
        loop_->clear();
    this->destroy_borrowed_(ctx, frame);
}
int GpwDft::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                              int budget) {
    if (!loop_ || !this->borrowed_backend_
        || ctx.exec.backend != this->borrowed_backend_
        || this->borrowed_frame_ != &frame)
        throw std::logic_error(
            "cuda::gpw::GpwDft: nested entry requires a matching parent");
    if (!frame.scalars
        || (ctx.exec.forces_requested
            && (!frame.atoms.fx || !frame.atoms.fy || !frame.atoms.fz)))
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: incomplete parent outputs");
    if (ctx.exec.stress_requested)
        cpu::gpw::internal::validate_stress_probe(stress_strain_h, stress_axes,
                                                  "cuda::gpw::GpwDft::stress");
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto geometry = host_geometry(frame, stream);
    const auto assembly = assemble_geometry_(prepare_(geometry));
    GpwWorkspace workspace;
    built_ = true;
    const bool resident =
        ctx.exec.forces_requested && !is_uks() && ngrids == 1 && !uses_kpath();
    std::array<double, 6> sigma{};
    solve_(assembly, workspace, nullptr, nullptr, nullptr, ctx, frame, budget,
           nullptr, resident ? &frame : nullptr,
           resident && ctx.exec.stress_requested ? &sigma : nullptr);
    if ((ctx.exec.forces_requested || ctx.exec.stress_requested)
        && !result_.converged)
        throw std::runtime_error(
            "cuda::gpw::GpwDft: nested derivatives require a converged SCF");
    if (ctx.exec.stress_requested && !resident)
        sigma = stress_from_state_(assembly, result_, workspace);
    if (ctx.exec.forces_requested && !resident)
        forces_from_state_(assembly, result_, workspace, stream, &frame);
    ScalarPublication value{};
    value.energy = result_.e_total * units::kHartreeInEv;
    for (int k = 0; k < 6; ++k)
        value.virial[k] = sigma[k] * units::kHartreePerBohr3InEvPerAngstrom3
                          * geometry.box.volume();
    accumulate_scalars<<<1, 1, 0, stream>>>(frame.scalars, value,
                                            ctx.exec.stress_requested);
    check_cuda(cudaGetLastError(), "publish nested GPW scalars");
    return result_.iters;
}

GpwResult& GpwDft::solve_(const GpwGeometry& geometry, GpwWorkspace& workspace,
                          const RealMatrix* guess_C, const RealMatrix* guess_P,
                          const RealMatrix* guess_P_beta, cuda::Context& ctx,
                          cuda::Frame& frame, int budget,
                          std::vector<std::array<double, 3>>* resident_force,
                          cuda::Frame* resident_target,
                          std::array<double, 6>* resident_stress) {
    struct ClearCallbacks {
        GpwLoopState& loop;
        ~ClearCallbacks() { loop.clear(); }
    } clear{*loop_};
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    result_ = GpwResult{};
    // Multi-k DIIS shares its loop across spin and grid representations.
    // Γ product path (guess_C/P) is not used here — multi-k cold-starts H0.
    if (uses_kpath()) {
        if (guess_C != nullptr || guess_P != nullptr || guess_P_beta != nullptr)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft::run: multi-k path ignores real Γ "
                "guess_C/guess_P; pass nullptr (complex P_k warm-start is a "
                "deeper slug)");
        return solve_kpoints_(geometry, workspace, ctx, frame, budget);
    }

    result_ = GpwResult{};
    const bool periodic = true;
    const double eps = eps_default;
    // Fine monom: mass-margin class (Si SG charge). Coarse monom: collint
    // window class so multi-level residual matches CPU collint MG.
    const double eps_win_fine = eps * kSphereRadiusEpsFine;
    const bool uks = is_uks();

    const auto& atoms = geometry.atoms;
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const auto* mimg = geometry.ao.mimg;
    const int nb = geometry.ao.nb();
    if (nb < 1)
        throw std::invalid_argument("cuda::gpw::GpwDft::run: empty AO basis");

    RealMatrix S, T, Vpp;
    build_STVpp(atoms, basis, radii, cell_, periodic, local_pp_on_grid, mimg, S,
                T, Vpp);
    const RealMatrix H0 = T + Vpp;

    const bool use_mg = ngrids > 1;
    const auto& mg = geometry.product_grid;
    const auto& grid = geometry.grid;

    const std::vector<double> n_ion = ionic_density(grid, atoms, periodic);
    double e_self = 0.0;
    for (const auto& a : atoms)
        e_self += core_self_energy(a);
    const auto core_overlap =
        cpu::gpw::internal::make_core_overlap_model(atoms, cell_, periodic);
    const double e_overlap =
        cpu::gpw::internal::core_overlap_energy(core_overlap);
    const std::vector<double> v_locsr =
        local_pp_on_grid ? local_pp_grid(grid, atoms, periodic)
                         : std::vector<double>{};

    const bool want_resident_force = resident_force || resident_target;
    std::unique_ptr<internal::GpwForceWorkspace> force_workspace;
    if (want_resident_force) {
        if (uks || use_mg)
            throw std::logic_error(
                "resident GPW force handoff requires Gamma RKS single grid");
        force_workspace =
            prepare_force_workspace_(geometry, core_overlap, stream);
    }

    const auto& pset = geometry.products;
    const DeviceProductTables product_tables(pset, /*bloch=*/false, stream);
    const int nlevels = static_cast<int>(product_tables.levels.size());
    const int nprod_tot = std::accumulate(product_tables.counts.begin(),
                                          product_tables.counts.end(), 0);
    if (nprod_tot < 1)
        throw std::runtime_error(
            "cuda::gpw::GpwDft::run: empty product list after build_products "
            "(basis/radius screening dropped every pair)");
    const int nprod_geom = product_tables.counts.front();
    const auto& fine_products = product_tables.levels.front();
    const auto* d_geom0 = fine_products.geom.as<DeviceProductGeom>();
    const auto* d_task_beg = fine_products.task_beg.as<int>();
    const auto* d_task_end = fine_products.task_end.as<int>();
    const int ntask = fine_products.ntask;

    CanonicalOrth orth(S, lindep_threshold);
    if (orth.s_min < -1e-8)
        throw std::runtime_error(
            "cuda::gpw::GpwDft: overlap not positive definite (s_min="
            + std::to_string(orth.s_min) + ")");
    const int n_need = uks ? std::max(n_alpha, n_beta) : n_occ;
    if (n_need > static_cast<int>(orth.X.shape(1)))
        throw std::runtime_error(
            "cuda::gpw::GpwDft: occupied count exceeds linearly independent "
            "directions");

    RealMatrix C0;
    if (guess_C != nullptr && static_cast<int>(guess_C->shape(0)) == nb
        && static_cast<int>(guess_C->shape(1)) == nb) {
        C0 = *guess_C;
    } else {
        C0 = std::get<1>(diagonalize_fock(H0, orth.X));
    }

    // Non-default stream for product SCF: grid upload + mid-SCF H2D/D2H + KS.

    // Device KS workspace: n_ion / v_loc on fine grid once (stream-ordered).
    DeviceKsBuffers dev;
    const long npts = grid.npts();
    const double w_fine = grid.weight();
    const double w_grid = w_fine; // UKS single-grid alias
    dev.alloc_grids(npts);
    const size_t bytes = static_cast<size_t>(npts) * sizeof(double);
    check_cuda(cudaMemcpyAsync(dev.d_n_ion, n_ion.data(), bytes,
                               cudaMemcpyHostToDevice, stream),
               "H2D n_ion");
    if (!v_locsr.empty())
        check_cuda(cudaMemcpyAsync(dev.d_v_loc, v_locsr.data(), bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "H2D v_loc");
    else
        check_cuda(cudaMemsetAsync(dev.d_v_loc, 0, bytes, stream),
                   "zero v_loc");

    const cpu::xc::XCType kxc = to_ks_xc(xc);
    const double* d_vloc_arg = v_locsr.empty() ? nullptr : dev.d_v_loc;
    const double eps_drop = eps * kProductMassMargin;
    const bool use_diis = diis_depth > 0;

    // Single-grid chain (RKS/UKS) vs multi-grid chain (RKS only).
    std::unique_ptr<KsChainDevice> ks_sg;
    std::unique_ptr<ProductMultigridWorkspace> ks_mg;
    if (use_mg) {
        ks_mg = std::make_unique<ProductMultigridWorkspace>(mg, product_tables,
                                                            eps, stream);
    } else {
        ks_sg = std::make_unique<KsChainDevice>(to_coll(grid, eps_win_fine),
                                                stream);
        if (uks)
            ks_sg->prepare_uks(kxc);
        dev.ensure_prods(nprod_geom, uks);
    }
    ProductWeightPackDevice wpack;
    wpack.build(stream, nb, product_tables.prims.as<DevicePrimRef>(),
                product_tables.contribs.as<DevicePrimContrib>());

    // T / Vpp on device for mid-SCF energy pieces without downloading P.
    EnergyWorkspace energies(stream);
    DeviceBuf t_buf;
    DeviceBuf vpp_buf;
    check_cuda(ATV::cuda::device_malloc(&t_buf.p, static_cast<size_t>(nb) * nb
                                                      * sizeof(double)),
               "malloc d_T");
    check_cuda(ATV::cuda::device_malloc(&vpp_buf.p, static_cast<size_t>(nb) * nb
                                                        * sizeof(double)),
               "malloc d_Vpp");
    double* d_T = t_buf.as<double>();
    double* d_Vpp = vpp_buf.as<double>();
    wpack.upload_matrix(T.data(), d_T);
    wpack.upload_matrix(Vpp.data(), d_Vpp);

    // H0 = T + Vpp on device once; mid-SCF H = H0 + V without V_AO D2H
    // (cuda-gpw-device-h-assemble; CUDA-only iron law).
    DeviceBuf h0_buf;
    DeviceBuf h_work_buf;
    const size_t mat_bytes =
        static_cast<size_t>(nb) * static_cast<size_t>(nb) * sizeof(double);
    check_cuda(ATV::cuda::device_malloc(&h0_buf.p, mat_bytes), "malloc d_H0");
    check_cuda(ATV::cuda::device_malloc(&h_work_buf.p, mat_bytes),
               "malloc d_H_work");
    double* d_H0 = h0_buf.as<double>();
    double* d_H_work = h_work_buf.as<double>();
    launch_add_mats(d_T, d_Vpp, d_H0, nb * nb, stream);

    // Fixed-density UKS uses caller-supplied Pa/Pb at the geometry boundary.
    DeviceBuf pa_buf;
    DeviceBuf pb_buf;
    double* d_Pa = nullptr;
    double* d_Pb = nullptr;
    if (uks) {
        const size_t nn = static_cast<size_t>(nb) * nb * sizeof(double);
        check_cuda(ATV::cuda::device_malloc(&pa_buf.p, nn), "malloc d_Pa");
        check_cuda(ATV::cuda::device_malloc(&pb_buf.p, nn), "malloc d_Pb");
        d_Pa = pa_buf.as<double>();
        d_Pb = pb_buf.as<double>();
    }

    // Boundary-only V download (final payload / max_iter==0). Not mid-SCF.
    auto download_V_host = [&]() -> RealMatrix {
        RealMatrix V = xt::zeros<double>({nb, nb});
        wpack.download_V(V.data());
        return V;
    };

    // ── Collinear UKS (Padé LSD / spin GGA; dual device DIIS, single grid) ──
    if (uks) {
        // use_mg is impossible after validate_slice_; ks_sg is live.
        RealMatrix Pa = build_density_matrix(C0, n_alpha, nb, 1.0);
        RealMatrix Pb = build_density_matrix(C0, n_beta, nb, 1.0);
        if (guess_P != nullptr) {
            if (static_cast<int>(guess_P->shape(0)) != nb
                || static_cast<int>(guess_P->shape(1)) != nb)
                throw std::invalid_argument(
                    "cuda::gpw::GpwDft::run: guess_P shape does not match nb");
            if (guess_P_beta == nullptr)
                throw std::invalid_argument("cuda::gpw::GpwDft::run: UKS "
                                            "guess_P requires guess_P_beta");
            if (static_cast<int>(guess_P_beta->shape(0)) != nb
                || static_cast<int>(guess_P_beta->shape(1)) != nb)
                throw std::invalid_argument(
                    "cuda::gpw::GpwDft::run: guess_P_beta shape does not match "
                    "nb");
            Pa = *guess_P;
            Pb = *guess_P_beta;
        } else if (guess_P_beta != nullptr) {
            throw std::invalid_argument(
                "cuda::gpw::GpwDft::run: guess_P_beta without guess_P");
        }

        // Dual-spin device Pulay DIIS + cuSOLVER eigen
        // (cuda-gpw-uks-device-diis). S/X shared; one channel per spin.
        const int n_mo_uks = static_cast<int>(orth.X.shape(1));
        AoDiisEigenDevice ao_a;
        AoDiisEigenDevice ao_b;
        ao_a.build(stream, nb, n_mo_uks, use_diis ? diis_depth : 0, n_alpha,
                   /*occ_factor=*/1.0, level_shift);
        ao_b.build(stream, nb, n_mo_uks, use_diis ? diis_depth : 0, n_beta,
                   /*occ_factor=*/1.0, level_shift);
        ao_a.reset();
        ao_b.reset();
        ao_a.upload_SX(S.data(), orth.X.data());
        ao_b.upload_SX(S.data(), orth.X.data());
        ao_a.upload_P(Pa.data());
        ao_b.upload_P(Pb.data());
        // Seed C for level-shift projector (CPU starts C_prev from C0).
        if (static_cast<int>(C0.shape(0)) == nb
            && static_cast<int>(C0.shape(1)) >= n_mo_uks) {
            ao_a.upload_C(C0.data());
            ao_b.upload_C(C0.data());
        }

        // Device H workspaces for α/β (cuda-gpw-uks-device-h).
        DeviceBuf ha_buf;
        DeviceBuf hb_buf;
        check_cuda(ATV::cuda::device_malloc(&ha_buf.p, mat_bytes),
                   "malloc d_Ha");
        check_cuda(ATV::cuda::device_malloc(&hb_buf.p, mat_bytes),
                   "malloc d_Hb");
        double* d_Ha = ha_buf.as<double>();
        double* d_Hb = hb_buf.as<double>();

        /// Mid-SCF: pack from device P, KS, scatter, H=H0+V on device.
        auto build_uks_energy_device = [&](const double* d_Pa_use,
                                           const double* d_Pb_use,
                                           bool store_grids) {
            wpack.pack_weights(d_Pa_use, d_geom0, dev.d_prods, nprod_geom,
                               eps_drop);
            wpack.pack_weights(d_Pb_use, d_geom0, dev.d_prods_b, nprod_geom,
                               eps_drop);
            if (ntask > 0) {
                wpack.apply_group_max_mag(dev.d_prods, d_task_beg, d_task_end,
                                          ntask);
                wpack.apply_group_max_mag(dev.d_prods_b, d_task_beg, d_task_end,
                                          ntask);
            }

            const auto e = ks_sg->run_uks(
                dev.d_prods, nprod_geom, dev.d_prods_b, nprod_geom, dev.d_n_ion,
                d_vloc_arg, dev.d_acc, dev.d_acc_b, kxc);

            wpack.scatter_acc(d_geom0, dev.d_acc, nprod_geom, w_grid);
            launch_add_mats(d_H0, wpack.d_V(), d_Ha, nb * nb, stream);
            wpack.scatter_acc(d_geom0, dev.d_acc_b, nprod_geom, w_grid);
            launch_add_mats(d_H0, wpack.d_V(), d_Hb, nb * nb, stream);

            if (store_grids) {
                std::vector<double> veff_a(static_cast<std::size_t>(npts));
                std::vector<double> veff_b(static_cast<std::size_t>(npts));
                std::vector<double> v_es(static_cast<std::size_t>(npts));
                check_cuda(cudaMemcpyAsync(veff_a.data(), ks_sg->d_veff(),
                                           bytes, cudaMemcpyDeviceToHost,
                                           stream),
                           "D2H veff_a boundary");
                check_cuda(cudaMemcpyAsync(veff_b.data(), ks_sg->d_veff_b(),
                                           bytes, cudaMemcpyDeviceToHost,
                                           stream),
                           "D2H veff_b boundary");
                check_cuda(cudaMemcpyAsync(v_es.data(), ks_sg->d_v_es(), bytes,
                                           cudaMemcpyDeviceToHost, stream),
                           "D2H v_es boundary");
                check_cuda(cudaStreamSynchronize(stream), "sync uks veff D2H");
                workspace.veff_a = std::move(veff_a);
                workspace.veff_b = std::move(veff_b);
                workspace.v_es = std::move(v_es);
                workspace.veff.clear();
            }

            auto* energy = energies.begin();
            wpack.frobenius(d_Pa_use, d_T, &energy->kinetic);
            wpack.frobenius(d_Pb_use, d_T, &energy->beta_kinetic);
            wpack.frobenius(d_Pa_use, d_Vpp, &energy->potential);
            wpack.frobenius(d_Pb_use, d_Vpp, &energy->beta_potential);
            energies.finish(e, e_self, e_overlap);
        };

        if (max_iter == 0) {
            if (guess_P == nullptr || guess_P_beta == nullptr)
                throw std::invalid_argument(
                    "cuda::gpw::GpwDft: max_iter==0 UKS requires guess_P and "
                    "guess_P_beta");
            wpack.upload_matrix(Pa.data(), d_Pa);
            wpack.upload_matrix(Pb.data(), d_Pb);
            build_uks_energy_device(d_Pa, d_Pb, /*store_grids=*/true);
            result_.e_total = energies.download(result_);
            result_.P = Pa;
            result_.P_beta = Pb;
            // Boundary host H.
            const RealMatrix Vb = download_V_host(); // last scatter was beta
            // Rebuild Va: re-scatter alpha for host H (boundary only).
            wpack.scatter_acc(d_geom0, dev.d_acc, nprod_geom, w_grid);
            const RealMatrix Va = download_V_host();
            result_.H_ks = H0 + Va;
            result_.H_ks_beta = H0 + Vb;
            result_.S = S;
            result_.converged = true;
            result_.iters = 0;
            return result_;
        }

        if (!use_diis)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft UKS: diis_depth>0 required for CUDA-only "
                "mid-path");

        loop_->ks_build = [&]() {
            build_uks_energy_device(ao_a.d_P(), ao_b.d_P(), false);
            const double* a = ao_a.residual_device(d_Ha);
            const double* b = ao_b.residual_device(d_Hb);
            energies.check(loop_->criterion.device, a, b, tol, residual_tol,
                           false, loop_->trace);
        };
        loop_->advance = [&]() {
            ao_a.advance_paired(ao_b, loop_->criterion.device);
        };
        drive_stages_(ctx, frame, budget);
        // Final KS at last density: energy + veff boundary + dual device eigen
        // payload. Device eigen of d_Ha/d_Hb replaces host store_converged_state_uks
        // → dual diagonalize_fock (cuda-gpw-uks-payload-device).
        {
            ao_a.download_P(Pa.data());
            ao_b.download_P(Pb.data());
            build_uks_energy_device(ao_a.d_P(), ao_b.d_P(),
                                    /*store_grids=*/true);
            result_.e_total = energies.download(result_);
            // Device eigen of assembled H = H0+V (already on d_Ha/d_Hb).
            // Boundary D2H of dual C/ε; densified d_P is not SCF energy density.
            result_.C = xt::zeros<double>({nb, n_mo_uks});
            result_.C_beta = xt::zeros<double>({nb, n_mo_uks});
            result_.eps.assign(static_cast<std::size_t>(n_mo_uks), 0.0);
            result_.eps_beta.assign(static_cast<std::size_t>(n_mo_uks), 0.0);
            ao_a.eigen_from_device(d_Ha, result_.eps.data(), result_.C.data());
            ao_b.eigen_from_device(d_Hb, result_.eps_beta.data(),
                                   result_.C_beta.data());
            // H_ks: boundary D2H of assembled device H (no host H0+V rebuild).
            result_.H_ks = xt::zeros<double>({nb, nb});
            result_.H_ks_beta = xt::zeros<double>({nb, nb});
            check_cuda(cudaMemcpyAsync(result_.H_ks.data(), d_Ha, mat_bytes,
                                       cudaMemcpyDeviceToHost, stream),
                       "D2H H_ks alpha payload");
            check_cuda(cudaMemcpyAsync(result_.H_ks_beta.data(), d_Hb,
                                       mat_bytes, cudaMemcpyDeviceToHost,
                                       stream),
                       "D2H H_ks beta payload");
            check_cuda(cudaStreamSynchronize(stream), "sync UKS H_ks payload");
            result_.s2 = spin_contamination_s2(result_.C, result_.C_beta, S,
                                               n_alpha, n_beta);
            result_.P = Pa;
            result_.P_beta = Pb;
            result_.S = S;
        }
        return result_;
    }

    // ── Closed-shell RKS (single-grid or multigrid) ───────────────────────
    RealMatrix P = build_density_matrix(C0, n_occ, nb, 2.0);
    if (guess_P != nullptr) {
        if (static_cast<int>(guess_P->shape(0)) != nb
            || static_cast<int>(guess_P->shape(1)) != nb)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft::run: guess_P shape does not match nb");
        P = *guess_P;
    }
    if (guess_P_beta != nullptr)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft::run: guess_P_beta is UKS-only (set n_alpha/"
            "n_beta)");

    // Device Pulay DIIS + cuSOLVER eigen for RKS mid-SCF
    // (cuda-gpw-device-diis-eigen). S/X fixed for the geometry; P refreshed.
    const int n_mo = static_cast<int>(orth.X.shape(1));
    AoDiisEigenDevice ao_scf;
    ao_scf.build(stream, nb, n_mo, use_diis ? diis_depth : 0, n_occ,
                 /*occ_factor=*/2.0, level_shift);
    if (want_resident_force)
        ao_scf.reserve_force_state();
    ao_scf.reset(); // clear DIIS history; does not touch S/X/P
    ao_scf.upload_SX(S.data(), orth.X.data());
    ao_scf.upload_P(P.data());
    // Seed C for level-shift projector (CPU starts C_prev from C0).
    if (static_cast<int>(C0.shape(0)) == nb
        && static_cast<int>(C0.shape(1)) >= n_mo) {
        ao_scf.upload_C(C0.data());
    }

    /// Device-P mid-SCF KS: pack → KS chain → scatter V → H=H0+V on device.
    /// Mid-path does **not** D2H V_AO (cuda-only iron law). Boundary-only
    /// downloads when `store_grids` (final payload / max_iter==0).
    auto build_energy_device = [&](const double* d_P_use, bool store_grids) {
        KsChainEnergies e{};
        KsEnergyView grid_energy{};

        if (!use_mg) {
            // Single-grid device product KS (cuda-gpw-product-collocate-pbc):
            // pack P→weights → sphere-window PBC collocate → Poisson/XC →
            // integrate → scatter V_AO. No mid-SCF P/ρ/V_AO DH (iron law).
            // Immutable compact-basis geometry is retained for resident forces / payload.
            wpack.pack_weights(d_P_use, d_geom0, dev.d_prods, nprod_geom,
                               eps_drop);
            if (ntask > 0)
                wpack.apply_group_max_mag(dev.d_prods, d_task_beg, d_task_end,
                                          ntask);
            grid_energy = ks_sg->run(dev.d_prods, nprod_geom, dev.d_n_ion,
                                     d_vloc_arg, dev.d_acc, kxc);
            if (store_grids && std::getenv("ATV_GPW_CUDA_TRACE") != nullptr) {
                e = grid_energy.download();
                // Diagnostic: ∫ρ after device product collocate (PBC check).
                DeviceBuf chg;
                check_cuda(ATV::cuda::device_malloc(&chg.p, sizeof(double)),
                           "malloc chg");
                collocate_integrate_rho(ks_sg->d_rho(), npts, w_grid,
                                        chg.as<double>(), stream);
                double q_el = 0.0;
                check_cuda(cudaMemcpyAsync(&q_el, chg.as<double>(),
                                           sizeof(double),
                                           cudaMemcpyDeviceToHost, stream),
                           "D2H charge diag");
                check_cuda(cudaStreamSynchronize(stream), "sync chg");
                std::fprintf(stderr,
                             "[cuda gpw sg] nprod=%d  Q_el=%.6f  "
                             "eH=%.6f eXC=%.6f\n",
                             nprod_geom, q_el, e.e_hartree, e.e_xc);
            }
            wpack.scatter_acc(d_geom0, dev.d_acc, nprod_geom, w_grid);
            if (store_grids) {
                std::vector<double> veff(static_cast<std::size_t>(npts));
                std::vector<double> v_es(static_cast<std::size_t>(npts));
                check_cuda(cudaMemcpyAsync(veff.data(), ks_sg->d_veff(), bytes,
                                           cudaMemcpyDeviceToHost, stream),
                           "D2H veff SG boundary");
                check_cuda(cudaMemcpyAsync(v_es.data(), ks_sg->d_v_es(), bytes,
                                           cudaMemcpyDeviceToHost, stream),
                           "D2H v_es SG boundary");
                check_cuda(cudaStreamSynchronize(stream), "sync SG veff D2H");
                workspace.veff = std::move(veff);
                workspace.v_es = std::move(v_es);
            }
        } else {
            // Multigrid product KS: default device monom multi-level
            // pack→KsMultiGridChain→scatter with collint group max|w| + group
            // Ltot window sizing (cuda-gpw-multigrid-device-ks). Host collint
            // at final payload retrieval is opt-in debug: ATV_GPW_CUDA_HOST_MG=1.
            const bool force_host_mg =
                std::getenv("ATV_GPW_CUDA_HOST_MG") != nullptr;
            if (store_grids && force_host_mg) {
                RealMatrix P_host = xt::zeros<double>({nb, nb});
                // d_P is column-major (xtensor RealMatrix / AoDiis).
                check_cuda(cudaMemcpyAsync(P_host.data(), d_P_use, mat_bytes,
                                           cudaMemcpyDeviceToHost, stream),
                           "D2H P for host MG KS");
                check_cuda(cudaStreamSynchronize(stream), "sync P D2H MG");
                // Row-major Pvec for CPU product_density_weight.
                std::vector<double> Pvec(static_cast<std::size_t>(nb) * nb);
                for (int i = 0; i < nb; ++i)
                    for (int j = 0; j < nb; ++j)
                        Pvec[static_cast<std::size_t>(i) * nb + j] =
                            P_host(i, j);
                std::vector<double> rho =
                    multigrid_collocate_rho(mg, pset, nb, Pvec, eps);
                const cpu::gpw::internal::KsGridRks ks =
                    cpu::gpw::internal::ks_grid_build_rks(
                        grid, rho, n_ion, v_locsr, xc, /*nonperiodic=*/false,
                        false, false, false);
                e.e_hartree = ks.e_hartree;
                e.e_xc = ks.e_xc;
                e.e_locgrid = ks.e_locgrid;
                const std::vector<double> Vflat =
                    multigrid_integrate_veff(mg, pset, nb, ks.veff, eps);
                RealMatrix Vgrid = xt::zeros<double>({nb, nb});
                for (int i = 0; i < nb; ++i)
                    for (int j = 0; j < nb; ++j)
                        Vgrid(i, j) =
                            Vflat[static_cast<std::size_t>(i) * nb + j];
                wpack.upload_matrix(Vgrid.data(), wpack.d_V());
                if (store_grids) {
                    workspace.veff = ks.veff;
                    workspace.v_es = ks.v_es;
                }
                if (store_grids
                    && std::getenv("ATV_GPW_CUDA_TRACE") != nullptr) {
                    double q_el = 0.0;
                    for (double v : rho)
                        q_el += v;
                    q_el *= w_fine;
                    std::fprintf(stderr,
                                 "[cuda gpw mg host-collint] nlev=%d "
                                 "nprod=%d  Q_el=%.6f  eH=%.6f eXC=%.6f\n",
                                 nlevels, nprod_tot, q_el, e.e_hartree, e.e_xc);
                }
            } else {
                grid_energy = ks_mg->run(wpack, d_P_use, dev.d_n_ion,
                                         d_vloc_arg, eps_drop, kxc);
                if (store_grids
                    && std::getenv("ATV_GPW_CUDA_TRACE") != nullptr) {
                    e = grid_energy.download();
                    DeviceBuf chg;
                    check_cuda(ATV::cuda::device_malloc(&chg.p, sizeof(double)),
                               "malloc mg chg");
                    collocate_integrate_rho(ks_mg->fine_chain().d_rho(), npts,
                                            w_fine, chg.as<double>(), stream);
                    double q_el = 0.0;
                    check_cuda(cudaMemcpyAsync(&q_el, chg.as<double>(),
                                               sizeof(double),
                                               cudaMemcpyDeviceToHost, stream),
                               "D2H mg charge diag");
                    check_cuda(cudaStreamSynchronize(stream), "sync mg chg");
                    std::fprintf(stderr,
                                 "[cuda gpw mg device-monom] nlev=%d "
                                 "nprod=%d  Q_el=%.6f  eH=%.6f eXC=%.6f\n",
                                 nlevels, nprod_tot, q_el, e.e_hartree, e.e_xc);
                }
                if (store_grids) {
                    std::vector<double> veff(static_cast<std::size_t>(npts));
                    std::vector<double> v_es(static_cast<std::size_t>(npts));
                    check_cuda(cudaMemcpyAsync(
                                   veff.data(), ks_mg->fine_chain().d_veff(),
                                   bytes, cudaMemcpyDeviceToHost, stream),
                               "D2H veff fine (boundary)");
                    check_cuda(cudaMemcpyAsync(
                                   v_es.data(), ks_mg->fine_chain().d_v_es(),
                                   bytes, cudaMemcpyDeviceToHost, stream),
                               "D2H v_es fine (boundary)");
                    check_cuda(cudaStreamSynchronize(stream),
                               "sync mg veff D2H");
                    workspace.veff = std::move(veff);
                    workspace.v_es = std::move(v_es);
                }
            }
        }

        // H = H0 + V on device (no V_AO D2H).
        launch_add_mats(d_H0, wpack.d_V(), d_H_work, nb * nb, stream);

        auto* energy = energies.begin();
        wpack.frobenius(d_P_use, d_T, &energy->kinetic);
        wpack.frobenius(d_P_use, d_Vpp, &energy->potential);
        energies.finish(grid_energy, e_self, e_overlap, e);
    };

    // Fixed-density path (Car–Parrinello-class single KS eval).
    if (max_iter == 0) {
        if (guess_P == nullptr)
            throw std::invalid_argument(
                "cuda::gpw::GpwDft: max_iter==0 requires guess_P");
        ao_scf.upload_P(P.data());
        build_energy_device(ao_scf.d_P(), /*store_grids=*/true);
        result_.e_total = energies.download(result_);
        result_.P = P;
        // Boundary: host H for last_result.
        const RealMatrix Vgrid = download_V_host();
        result_.H_ks = H0 + Vgrid;
        result_.S = S;
        result_.converged = true;
        result_.iters = 0;
        return result_;
    }

    if (!use_diis)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft: linear density mixing mid-SCF still requires "
            "host P blend (DH). Set diis_depth>0 for CUDA-only mid-path "
            "(default), or use cpu::gpw::GpwDft.");

    loop_->ks_build = [&]() {
        build_energy_device(ao_scf.d_P(), false);
        const double* residual = ao_scf.residual_device(d_H_work);
        energies.check(loop_->criterion.device, residual, nullptr, tol,
                       residual_tol, true, loop_->trace);
    };
    loop_->advance = [&]() { ao_scf.advance(loop_->criterion.device); };
    drive_stages_(ctx, frame, budget);
    // Final physical KS at accepted P. A force request consumes that device
    // state before any scientific payload is retrieved or any workspace dies.
    {
        const bool live_force = want_resident_force && result_.converged;
        build_energy_device(ao_scf.d_P(), /*store_grids=*/!live_force);

        if (live_force) {
            {
                ForceProfileRange profile(stream);
                ao_scf.finalize_physical_force_state(d_H_work);
                force_workspace->evaluate(ao_scf.d_P(), ao_scf.d_W(),
                                          ks_sg->d_veff(), ks_sg->d_v_es(),
                                          local_pp_on_grid);
            } // End capture before all final Frame / last_result retrieval.
            workspace.veff.resize(static_cast<std::size_t>(npts));
            workspace.v_es.resize(static_cast<std::size_t>(npts));
            check_cuda(cudaMemcpyAsync(workspace.veff.data(), ks_sg->d_veff(),
                                       bytes, cudaMemcpyDeviceToHost, stream),
                       "final veff payload");
            check_cuda(cudaMemcpyAsync(workspace.v_es.data(), ks_sg->d_v_es(),
                                       bytes, cudaMemcpyDeviceToHost, stream),
                       "final v_es payload");
        }
        result_.e_total = energies.download(result_);
        // Accepted P is retained independently of the final raw-H eigenspace.
        ao_scf.download_P(P.data());
        result_.C = xt::zeros<double>({nb, n_mo});
        result_.eps.assign(static_cast<std::size_t>(n_mo), 0.0);
        if (live_force) {
            ao_scf.download_eig(result_.eps.data());
            ao_scf.download_C(result_.C.data());
        } else {
            ao_scf.eigen_from_device(d_H_work, result_.eps.data(),
                                     result_.C.data());
        }
        result_.H_ks = xt::zeros<double>({nb, nb});
        check_cuda(cudaMemcpyAsync(result_.H_ks.data(), d_H_work, mat_bytes,
                                   cudaMemcpyDeviceToHost, stream),
                   "final H_ks payload");
        check_cuda(cudaStreamSynchronize(stream),
                   "final accepted-state payload fence");
        result_.P = P;
        result_.S = S;
        if (live_force) {
            // Match the original transaction: a fallible requested stress
            // assembly must succeed before parent force columns are touched.
            if (resident_stress)
                *resident_stress =
                    stress_from_state_(geometry, result_, workspace);
            if (resident_target) {
                const int na = static_cast<int>(atoms.size());
                publish_force<<<(na + 255) / 256, 256, 0, stream>>>(
                    *resident_target, force_workspace->d_forces(), nullptr, na,
                    units::kHartreePerBohrInEvPerAngstrom);
                check_cuda(cudaGetLastError(), "publish resident GPW forces");
            }
            if (resident_force) {
                std::vector<double> final_force(3 * atoms.size());
                struct ReadbackFence {
                    cudaStream_t stream;
                    ~ReadbackFence() { cudaStreamSynchronize(stream); }
                } fence{stream};
                check_cuda(cudaMemcpyAsync(final_force.data(),
                                           force_workspace->d_forces(),
                                           final_force.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, stream),
                           "final Frame force boundary");
                check_cuda(cudaStreamSynchronize(stream),
                           "final Frame force fence");
                resident_force->resize(atoms.size());
                for (std::size_t a = 0; a < atoms.size(); ++a)
                    for (int k = 0; k < 3; ++k)
                        (*resident_force)[a][k] = final_force[3 * a + k];
            }
        }
    }
    return result_;
}

namespace {

// ── Cold Gamma RKS force geometry and legacy hybrid-state admission ──

using cpu::gpw::GridPrimitive;
using cpu::gpw::Prim;

GridBasisFunction deriv_bf(const GridBasisFunction& bf, int k) {
    GridBasisFunction d;
    d.reserve(bf.size() * 2);
    for (const auto& p : bf) {
        GridPrimitive up = p;
        up.l[k] += 1;
        up.coeff = p.coeff * 2.0 * p.alpha;
        d.push_back(up);
        if (p.l[k] > 0) {
            GridPrimitive dn = p;
            dn.coeff = p.coeff * (-static_cast<double>(p.l[k]));
            dn.l[k] -= 1;
            d.push_back(dn);
        }
    }
    return d;
}

Prim to_prim(const GridPrimitive& p) {
    Prim q;
    q.alpha = p.alpha;
    q.center[0] = p.center[0];
    q.center[1] = p.center[1];
    q.center[2] = p.center[2];
    q.l[0] = p.l[0];
    q.l[1] = p.l[1];
    q.l[2] = p.l[2];
    return q;
}

// Nonlocal (and optional analytic local) V_pp image sum — twin of CPU
// gpw_forces.cpp::vpp_images. First-slice always has local on grid, so
// with_local=false and only nonlocal channels contribute (often empty for H).
double vpp_images(const GridBasisFunction& a, const GridBasisFunction& b,
                  const std::vector<const GpwAtom*>& centers, const double L[3],
                  const int m[3], double reach, bool with_local) {
    if (a.empty() || b.empty())
        return 0.0;
    const double* ac = a[0].center;
    const double* bc = b[0].center;
    const double reach2 = reach * reach;
    const bool per = m[0] || m[1] || m[2];
    double v = 0.0;
    for (const auto& p : a) {
        const Prim pp = to_prim(p);
        for (const auto& q0 : b) {
            const double cc = p.coeff * q0.coeff;
            if (cc == 0.0)
                continue;
            const double aa = p.alpha;
            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        const double sx = ac[0] - bc[0] - tx * L[0];
                        const double sy = ac[1] - bc[1] - ty * L[1];
                        const double sz = ac[2] - bc[2] - tz * L[2];
                        if (sx * sx + sy * sy + sz * sz > reach2)
                            continue;
                        GridPrimitive q = q0;
                        q.center[0] += tx * L[0];
                        q.center[1] += ty * L[1];
                        q.center[2] += tz * L[2];
                        const double bb = q.alpha, g = aa + bb;
                        double P[3];
                        for (int d = 0; d < 3; ++d)
                            P[d] = (aa * p.center[d] + bb * q.center[d]) / g;
                        const Prim qq = to_prim(q);
                        for (const GpwAtom* Cp : centers) {
                            const GpwAtom& C = *Cp;
                            double apos[3];
                            for (int d = 0; d < 3; ++d) {
                                apos[d] = C.pos[d];
                                if (per && L[d] > 0.0)
                                    apos[d] -= L[d]
                                               * std::nearbyint(
                                                   (C.pos[d] - P[d]) / L[d]);
                            }
                            if (with_local && !C.cloc.empty())
                                v += cc
                                     * cpu::gpw::gth_local_sr(pp, qq, apos,
                                                              C.rloc, C.cloc);
                            for (const auto& ch : C.nonlocal)
                                v += cc
                                     * cpu::gpw::gth_nonlocal(pp, qq, apos, ch);
                        }
                    }
        }
    }
    return v;
}

} // namespace

std::unique_ptr<internal::GpwForceWorkspace>
GpwDft::prepare_force_workspace_(const GpwGeometry& geometry,
                                 const gaussian_core::Model& core_overlap,
                                 cudaStream_t stream) {
    // Geometry-only work, performed before iteration zero. The coefficients
    // below exactly match the old AO Pulay expression and image convention;
    // neither density P nor energy-weighted density W exists on the host here.
    const auto& atoms = geometry.atoms;
    const auto& basis = geometry.ao.basis;
    const auto& radii = geometry.ao.radii;
    const double rmax = geometry.ao.rmax;
    const int nb = geometry.ao.nb();
    const int na = static_cast<int>(atoms.size());
    const bool periodic = !nonperiodic, analytic_loc = !local_pp_on_grid;
    const auto& grid = geometry.grid;
    if (geometry.cbg.npts != grid.npts())
        throw std::logic_error(
            "resident GPW forces require the assembled compact basis grid");
    std::vector<int> offsets(atoms.size() + 1, 0),
        owner(static_cast<std::size_t>(nb), 0);
    for (int a = 0; a < na; ++a)
        offsets[a + 1] = offsets[a] + static_cast<int>(atoms[a].basis.size());
    for (int a = 0; a < na; ++a)
        for (int mu = offsets[a]; mu < offsets[a + 1]; ++mu)
            owner[mu] = a;
    std::vector<std::array<GridBasisFunction, 3>> derivative(
        static_cast<std::size_t>(nb));
    std::vector<std::array<double, 3>> derivative_radius(
        static_cast<std::size_t>(nb));
    double drmax = 0;
    for (int mu = 0; mu < nb; ++mu) {
        for (int k = 0; k < 3; ++k) {
            derivative[mu][k] = deriv_bf(basis[mu], k);
            derivative_radius[mu][k] =
                basis_function_radius(derivative[mu][k], eps_default);
            drmax = std::max(drmax, derivative_radius[mu][k]);
        }
    }
    int images[3];
    pair_image_counts(cell_, periodic, std::max(2 * rmax, drmax + rmax),
                      images);
    std::vector<const GpwAtom*> all;
    all.reserve(atoms.size());
    bool any_nonlocal = false;
    for (const auto& atom : atoms) {
        all.push_back(&atom);
        any_nonlocal |= !atom.nonlocal.empty();
    }
    std::vector<internal::AoForceEntry> entries;
    // Reserve a small streaming prefix, never a Nat*nb*nb tensor.
    entries.reserve(
        std::min<std::size_t>(3 * basis.size() * basis.size(), 65536));
    for (int a = 0; a < na; ++a)
        for (int k = 0; k < 3; ++k) {
            for (int mu = offsets[a]; mu < offsets[a + 1]; ++mu)
                for (int nu = 0; nu < nb; ++nu) {
                    double overlap = 0, kinetic = 0;
                    const double reach = derivative_radius[mu][k] + radii[nu];
                    contracted_ST_periodic(derivative[mu][k], basis[nu], cell_,
                                           images, reach, overlap, kinetic);
                    const double v =
                        (any_nonlocal || analytic_loc)
                            ? vpp_images(derivative[mu][k], basis[nu], all,
                                         cell_, images, reach, analytic_loc)
                            : 0;
                    const double s = 2 * overlap, p = -2 * kinetic - 2 * v;
                    if (s != 0 || p != 0)
                        entries.push_back({3 * a + k, mu + nu * nb, s, p});
                }
            // Exact-zero absence of a GTH operator is not numerical screening.
            if (atoms[a].nonlocal.empty()
                && (!analytic_loc || atoms[a].cloc.empty()))
                continue;
            const std::vector<const GpwAtom*> only = {&atoms[a]};
            for (int mu = 0; mu < nb; ++mu)
                for (int nu = 0; nu < nb; ++nu) {
                    const double reach = derivative_radius[mu][k] + radii[nu];
                    const double p =
                        2
                        * vpp_images(derivative[mu][k], basis[nu], only, cell_,
                                     images, reach, analytic_loc);
                    if (p != 0)
                        entries.push_back({3 * a + k, mu + nu * nb, 0, p});
                }
        }
    std::vector<GridBasisFunction> derivative_flat(3 * basis.size());
    for (int mu = 0; mu < nb; ++mu)
        for (int k = 0; k < 3; ++k)
            derivative_flat[3 * mu + k] = std::move(derivative[mu][k]);
    const auto derivatives =
        build_compact_basis_grid(grid, derivative_flat, periodic, eps_default);
    std::vector<internal::DeviceForceAtom> force_atoms(atoms.size());
    for (int a = 0; a < na; ++a) {
        auto& out = force_atoms[a];
        const auto& atom = atoms[a];
        for (int k = 0; k < 3; ++k)
            out.pos[k] = atom.pos[k];
        out.z_val = atom.z_val;
        out.rloc = atom.rloc;
        out.n_cloc = static_cast<int>(std::min(
            atom.cloc.size(), static_cast<std::size_t>(internal::kMaxCloc)));
        for (int k = 0; k < out.n_cloc; ++k)
            out.cloc[k] = atom.cloc[k];
    }
    auto workspace = std::make_unique<internal::GpwForceWorkspace>();
    workspace->build(to_coll(grid), geometry.cbg, derivatives, owner,
                     force_atoms, entries, core_overlap.pairs(), stream);
    if (std::getenv("ATV_GPW_CUDA_TRACE"))
        std::fprintf(stderr,
                     "[cuda gpw force cold] ao_entries=%zu geometry_bytes=%zu "
                     "scratch_bytes=%zu W_P_bytes=%zu\n",
                     workspace->ao_entries(), workspace->geometry_bytes(),
                     workspace->scratch_bytes(),
                     2 * basis.size() * basis.size() * sizeof(double));
    return workspace;
}

cpu::gpw::GpwDft GpwDft::cpu_shell_() const {
    const auto& m = *this;
    cpu::gpw::GpwDft c(m.kinds, m.cutoff_ry, m.xc, m.subgrid_cutoffs_ry);
    cpu::gpw::internal::GpwDftAccess::set_cell(
        c, {m.cell_[0], m.cell_[1], m.cell_[2]});
    c.ngrids = m.ngrids;
    c.rel_cutoff = m.rel_cutoff;
    c.progression_factor = m.progression_factor;
    c.commensurate = m.commensurate;
    c.n_occ = m.n_occ;
    c.n_alpha = m.n_alpha;
    c.n_beta = m.n_beta;
    c.max_iter = m.max_iter;
    c.tol = m.tol;
    c.residual_tol = m.residual_tol;
    c.eps_default = m.eps_default;
    c.mix = m.mix;
    c.diis_depth = m.diis_depth;
    c.lindep_threshold = m.lindep_threshold;
    c.level_shift = m.level_shift;
    c.nonperiodic = m.nonperiodic;
    c.local_pp_on_grid = m.local_pp_on_grid;
    c.use_ot = m.use_ot;
    c.k_time_reversal = m.k_time_reversal;
    c.k_gamma_centered = m.k_gamma_centered;
    c.stress_strain_h = m.stress_strain_h;
    c.stress_axes = m.stress_axes;
    c.k_points = m.k_points;
    c.k_point_weights = m.k_point_weights;
    for (int d = 0; d < 3; ++d)
        c.k_mesh[d] = m.k_mesh[d];
    return c;
}

std::vector<std::array<double, 3>>
GpwDft::forces_from_state_(const GpwGeometry& geometry, const GpwResult& scf,
                           const GpwWorkspace& workspace, cudaStream_t stream,
                           cuda::Frame* accumulate_into) {
    if (!scf.converged)
        throw std::runtime_error(
            "cuda::gpw::GpwDft::forces: SCF did not converge");
    if (!is_uks() && !uses_kpath() && ngrids == 1) {
        if (scf.P.size() == 0 || scf.C.size() == 0 || scf.eps.empty())
            throw std::runtime_error(
                "cuda::gpw::GpwDft::forces: converged result missing P/C/eps");
        if (workspace.veff.empty() || workspace.v_es.empty())
            throw std::runtime_error(
                "cuda::gpw::GpwDft::forces: missing SCF grids");
        throw std::runtime_error("cuda::gpw::GpwDft::forces: Gamma single-grid "
                                 "force requires live device SCF state");
    }
    // Host contractions borrow the same geometry and accepted SCF workspace.
    auto shell = cpu_shell_();
    auto force = cpu::gpw::internal::gpw_forces_from_scf(geometry, shell, scf,
                                                         workspace);
    if (accumulate_into) {
        accumulate_host_forces(force, *accumulate_into, stream);
        return {};
    }
    return force;
}

std::array<double, 6>
GpwDft::stress_from_state_(const GpwGeometry& geometry, const GpwResult& scf,
                           const GpwWorkspace& workspace) const {
    if (!scf.converged)
        throw std::invalid_argument(
            "cuda::gpw::GpwDft::stress: supplied state is not converged");
    auto shell = cpu_shell_();
    return cpu::gpw::internal::gpw_stress_at_state_impl(
        geometry, shell, scf, workspace, stress_strain_h, stress_axes);
}

} // namespace gpw
} // namespace cuda
} // namespace ATV
