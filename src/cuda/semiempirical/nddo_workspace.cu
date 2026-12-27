/// @file cuda/semiempirical/nddo_workspace.cu
/// @brief Native NDDO physical steps over persistent FP64 device storage.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/transform_iterator.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_forces.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_hcore.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_two_electron.cuh"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_parameters.h"

namespace ATV::cuda::semiempirical::internal {
void check_solver(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("NDDO cuSOLVER failure: "
                                 + std::to_string(status));
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("NDDO cuBLAS failure: "
                                 + std::to_string(status));
}
namespace {
int matrix_size(int n) {
    if (n <= 0 || n > std::numeric_limits<int>::max() / n)
        throw std::invalid_argument("NDDO invalid dense matrix extent");
    return n * n;
}
struct DensityDifference {
    const double *current, *next;
    __host__ __device__ double operator()(int i) const {
        const double delta = fabs(next[i] - current[i]);
        return isfinite(delta) ? delta : HUGE_VAL;
    }
};
using DifferenceIterator =
    thrust::transform_iterator<DensityDifference,
                               thrust::counting_iterator<int>>;

__global__ void inspect_identity(int count, const int* types,
                                 const NDDOAtom* atoms, const double* box,
                                 NddoMetrics* metrics) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && types[i] != atoms[i].atomic_number)
        atomicExch(&metrics->identity_changed, 1);
    // A nonzero cell is periodic in the current Frame contract. Molecules only.
    if (i < 9 && (!isfinite(box[i]) || box[i] != 0))
        atomicExch(&metrics->pair_error, 3);
}
__global__ void initial_density(int count, int n, const NDDOAtom* atoms,
                                double* p, int charge) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto& a = atoms[i];
    // CPU initial_diagonal_density_guess, including the uniform charge shift.
    const double value = a.core_charge / a.n_orbitals - charge / (n + 1.e-10);
    for (int k = 0; k < a.n_orbitals; ++k) {
        const int mu = a.first_ao + k;
        p[static_cast<std::size_t>(mu) * n + mu] = value;
    }
}
__global__ void prepare_metrics(NddoMetrics* m, int cap, double dtol,
                                double etol, bool external) {
    m->cap = cap;
    m->dtol = dtol;
    m->etol = etol;
    m->external = external;
    // The two-center Fock primitive reuses pair_error.
    m->core_error = m->pair_error || !isfinite(m->nuclear_energy);
    m->enabled = 1;
    m->valid = false;
    m->decision = {};
    m->verdict = Verdict::Continue;
    m->iterations = 0;
    m->rotations = 0;
    m->rotation_error = false;
    m->previous_rotation = 1.e-5;
    m->energy = 0;
    m->previous_energy = HUGE_VAL;
    m->energy_delta = HUGE_VAL;
    m->density_delta = HUGE_VAL;
    m->eigen_info = 0;
}
__global__ void energy_metrics(NddoMetrics* m) {
    m->energy += m->nuclear_energy;
    m->energy_delta = fabs(m->energy - m->previous_energy);
    // This update changes no judgement: the first residual is infinity, as CPU.
    m->previous_energy = m->energy;
}
__global__ void publish_result(int count, const double* charges,
                               const NddoMetrics* metrics, const double* forces,
                               cuda::Frame frame, bool accumulate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (metrics->pair_error || metrics->rotation_error
#ifndef ATV_GPU_HIP
        || metrics->verdict != Verdict::Converged
#endif
    ) {
        if (accumulate && i == 0)
            raise_force_fault(frame.force_fault, ForceFault::kNddoForce, -1);
        return;
    }
    if (i < count) {
        frame.atoms.charge[i] = charges[i];
        if (forces) {
            if (accumulate) {
                add_force_owned(frame.atoms.fx, i, forces[3 * i],
                                frame.force_fault);
                add_force_owned(frame.atoms.fy, i, forces[3 * i + 1],
                                frame.force_fault);
                add_force_owned(frame.atoms.fz, i, forces[3 * i + 2],
                                frame.force_fault);
            } else {
                store_force(frame.atoms.fx, i, forces[3 * i],
                            frame.force_fault);
                store_force(frame.atoms.fy, i, forces[3 * i + 1],
                            frame.force_fault);
                store_force(frame.atoms.fz, i, forces[3 * i + 2],
                            frame.force_fault);
            }
        }
    }
    if (i == 0) {
        if (accumulate)
            frame.scalars->energy += metrics->energy;
        else
            frame.scalars->energy = metrics->energy;
    }
}
} // namespace

std::size_t density_residual_workspace_bytes(int n) {
    const int nn = matrix_size(n);
    DifferenceIterator input(thrust::counting_iterator<int>(0),
                             {nullptr, nullptr});
    std::size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, bytes, input,
                                          static_cast<double*>(nullptr), nn));
    return bytes;
}
void density_residual(int n, const double* current, const double* next,
                      double* result, void* scratch, std::size_t bytes,
                      cudaStream_t stream) {
    const int nn = matrix_size(n);
    if (!current || !next || !result || !scratch)
        throw std::invalid_argument(
            "NDDO density residual requires device storage");
    DifferenceIterator input(thrust::counting_iterator<int>(0),
                             {current, next});
    ATV_CUDA_CHECK(
        cub::DeviceReduce::Max(scratch, bytes, input, result, nn, stream));
}

NddoWorkspace::NddoWorkspace(ATV::semiempirical::SemiEmpiricalMethod identity,
                             int q)
    : stages{{{*this, ATV::nddo::Phase::diagonalize},
              {*this, ATV::nddo::Phase::density},
              {*this, ATV::nddo::Phase::fock},
              {*this, ATV::nddo::Phase::check}}},
      criterion(*this), method(identity), charge(q) {
    switch (method) {
    case ATV::semiempirical::SemiEmpiricalMethod::AM1:
    case ATV::semiempirical::SemiEmpiricalMethod::RM1:
    case ATV::semiempirical::SemiEmpiricalMethod::MNDO:
    case ATV::semiempirical::SemiEmpiricalMethod::PM3:
        break;
    default:
        throw std::invalid_argument("CUDA NDDO method identity is invalid");
    }
    result.method = method;
    result.reference = std::string("Native CUDA ")
                       + ATV::semiempirical::nddo_method_name(method)
                       + " NDDO, shared published parameters";
}
NddoWorkspace::~NddoWorkspace() { release(); }
void NddoWorkspace::release(bool keep_observers) noexcept {
#ifndef ATV_GPU_HIP
    invalidate_graph();
    if (!keep_observers && checks) {
        cudaFreeHost(checks);
        checks = device_checks = nullptr;
        check_capacity = 0;
    }
    if (pivot_params)
        cusolverDnDestroySyevjInfo(pivot_params);
    pivot_params = nullptr;
    if (solver_params)
        cusolverDnDestroyParams(solver_params);
    solver_params = nullptr;
#endif
    if (solver)
        cusolverDnDestroy(solver);
    if (blas)
        cublasDestroy(blas);
    cudaFree(eigen_work);
    cudaFree(matrices);
    cudaFree(atoms);
    cudaFree(eigenvalues);
    cudaFree(charges);
    cudaFree(forces);
    cudaFree(metrics);
    cudaFree(scratch);
    if (host_metrics)
        cudaFreeHost(host_metrics);
    solver = nullptr;
    blas = nullptr;
    eigen_work = nullptr;
    matrices = nullptr;
    atoms = nullptr;
    eigenvalues = nullptr;
    charges = nullptr;
    forces = nullptr;
    metrics = nullptr;
    scratch = nullptr;
    host_metrics = nullptr;
    h = f = c = p = next = accepted_p = pending_p = force_p = nullptr;
    n = n_atoms = occupied = 0;
    accepted = false;
    pending = false;
    results_on_host = forces_valid = false;
    result.converged = false;
}

void NddoWorkspace::ensure(const cuda::Frame& frame, cudaStream_t stream,
                           bool trial_evaluation) {
    if (cuda::kPrecisionMode != cuda::PrecisionMode::Double)
        throw std::invalid_argument("CUDA NDDO requires FP64 Frame storage");
    const int count = frame.n_atoms();
    if (count > 0 && !frame.atoms.atomic_number)
        throw std::invalid_argument(
            std::string("CUDA NDDO: device frame has no species column; ")
            + atom_field_how_to("atomic_number"));
    if (count <= 0 || !frame.box || !frame.scalars || !frame.atoms.charge
        || !frame.atoms.x || !frame.atoms.y || !frame.atoms.z)
        throw std::invalid_argument(
            "CUDA NDDO requires a nonempty molecular Frame");
    bool changed = count != n_atoms || !matrices;
    if (!changed) {
        ATV_CUDA_CHECK(cudaMemsetAsync(&metrics->identity_changed, 0,
                                       sizeof(int), stream));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(&metrics->pair_error, 0, sizeof(int), stream));
        inspect_identity<<<grid_size(std::max(count, 9)), kDefaultBlock, 0,
                           stream>>>(count, frame.atoms.atomic_number, atoms,
                                     frame.box, metrics);
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics,
                                       sizeof(NddoMetrics),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host_metrics->pair_error)
            throw std::invalid_argument(
                "CUDA NDDO supports isolated molecules without a cell");
        changed = host_metrics->identity_changed != 0;
    }
    if (changed) {
        if (trial_evaluation && matrices)
            throw std::invalid_argument("CUDA NDDO trial evaluations cannot "
                                        "change molecular identity");
        // Atom identities are build metadata, never electronic scientific arrays.
        std::vector<int> types(count);
        double box[9];
        ATV_CUDA_CHECK(cudaMemcpyAsync(types.data(), frame.atoms.atomic_number,
                                       count * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(box, frame.box, sizeof(box),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (double b : box)
            if (!std::isfinite(b) || b != 0)
                throw std::invalid_argument(
                    "CUDA NDDO supports isolated molecules without a cell");
        int nao = 0;
        long long electrons = -static_cast<long long>(charge);
        double eisol = 0, heat = 0;
        std::vector<NDDOAtom> descriptors;
        descriptors.reserve(count);
        for (const int z : types) {
            if (z != 1 && z != 6 && z != 7 && z != 8)
                throw std::invalid_argument(
                    "CUDA NDDO currently supports CHNO only");
            const auto* a = ATV::semiempirical::nddo_parameter(method, z);
            if (!a)
                throw std::invalid_argument("CUDA NDDO parameter is missing");
            NDDOAtom d{nao,    a->n_orbitals, a->core_charge, a->uss, a->upp,
                       a->gss, a->gsp,        a->gpp,         a->gp2, a->hsp,
                       a->dd,  a->qq,         a->am,          a->ad,  a->aq};
            d.atomic_number = z;
            d.zs = a->zs;
            d.zp = a->zp;
            d.betas = a->betas;
            d.betap = a->betap;
            d.alp = a->alp;
            for (int g = 0; g < 4; ++g) {
                d.guess1[g] = a->guess1[g];
                d.guess2[g] = a->guess2[g];
                d.guess3[g] = a->guess3[g];
            }
            descriptors.push_back(d);
            if (nao > 46340 - a->n_orbitals)
                throw std::invalid_argument("CUDA NDDO matrix is too large");
            nao += a->n_orbitals;
            electrons += static_cast<int>(a->core_charge);
            eisol += a->eisol;
            heat += ATV::semiempirical::nddo_atomic_heat_kcal_mol(method, z);
        }
        if (electrons % 2 != 0 || electrons <= 0 || electrons > 2 * nao)
            throw std::invalid_argument("CUDA NDDO requires a closed shell");
        release(true);
        try {
            n = nao;
            n_atoms = count;
            occupied = electrons / 2;
            sum_eisol = eisol;
            sum_atomic_heat = heat;
            const std::size_t nn = matrix_size(n);
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&matrices, 8 * nn * sizeof(double)));
            h = matrices;
            f = h + nn;
            c = f + nn;
            p = c + nn;
            next = p + nn;
            accepted_p = next + nn;
            pending_p = accepted_p + nn;
            force_p = pending_p + nn;
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&atoms, n_atoms * sizeof(NDDOAtom)));
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&eigenvalues, n * sizeof(double)));
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&charges, n_atoms * sizeof(double)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &forces,
                3 * static_cast<std::size_t>(n_atoms) * sizeof(double)));
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&metrics, sizeof(NddoMetrics)));
            ATV_CUDA_CHECK(cudaMallocHost(&host_metrics, sizeof(NddoMetrics)));
            ATV_CUDA_CHECK(
                cudaMemsetAsync(metrics, 0, sizeof(NddoMetrics), stream));
            ATV_CUDA_CHECK(cudaMemcpyAsync(atoms, descriptors.data(),
                                           n_atoms * sizeof(NDDOAtom),
                                           cudaMemcpyHostToDevice, stream));
            check_blas(cublasCreate(&blas));
            check_blas(cublasSetStream(blas, stream));
            check_solver(cusolverDnCreate(&solver));
            check_solver(cusolverDnSetStream(solver, stream));
#ifndef ATV_GPU_HIP
            setup_solver();
#else
            check_solver(cusolverDnDsyevd_bufferSize(
                solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, c,
                n, eigenvalues, &eigen_work_size));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &eigen_work, std::max(1, eigen_work_size) * sizeof(double)));
#endif
            scratch_bytes = std::max(electronic_energy_workspace_bytes(n),
                                     density_residual_workspace_bytes(n));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&scratch, scratch_bytes));
            result.mulliken_charges.resize(n_atoms);
            result.forces_ev_a.reserve(3 * static_cast<std::size_t>(n_atoms));
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            release(true);
            throw;
        }
    }
    check_blas(cublasSetStream(blas, stream));
    check_solver(cusolverDnSetStream(solver, stream));
}

void NddoWorkspace::prepare(const cuda::Frame& frame, cudaStream_t stream,
                            int cap) {
    if (!matrices)
        throw std::logic_error("NDDO workspace was not built");
    result.converged = false;
    result.iterations = 0;
    result.forces_ev_a.clear();
    results_on_host = forces_valid = false;
    hcore(n_atoms, n, atoms, reinterpret_cast<const double*>(frame.atoms.x),
          reinterpret_cast<const double*>(frame.atoms.y),
          reinterpret_cast<const double*>(frame.atoms.z), h,
          &metrics->nuclear_energy, &metrics->pair_error, stream);
#ifdef ATV_GPU_HIP
    // Hcore validation precedes Fock, whose primitive resets its own status.
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics, sizeof(NddoMetrics),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (host_metrics->pair_error
        || !std::isfinite(host_metrics->nuclear_energy))
        throw std::invalid_argument(
            "CUDA NDDO invalid geometry or core Hamiltonian");
#endif
    const std::size_t bytes = static_cast<std::size_t>(n) * n * sizeof(double);
    if (pending || accepted)
        ATV_CUDA_CHECK(cudaMemcpyAsync(p, pending ? pending_p : accepted_p,
                                       bytes, cudaMemcpyDeviceToDevice,
                                       stream));
    else {
        ATV_CUDA_CHECK(cudaMemsetAsync(p, 0, bytes, stream));
        initial_density<<<grid_size(n_atoms), kDefaultBlock, 0, stream>>>(
            n_atoms, n, atoms, p, charge);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    bool external = false;
#ifndef ATV_GPU_HIP
    external = checks || !policies.empty();
#endif
    prepare_metrics<<<1, 1, 0, stream>>>(metrics, cap, criterion.density_tol,
                                         criterion.energy_tol, external);
    ATV_CUDA_CHECK(cudaGetLastError());
    fock(frame, stream);
#ifdef ATV_GPU_HIP
    // Do not enter a library eigen solve with failed pair data.
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics, sizeof(NddoMetrics),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (host_metrics->pair_error)
        throw std::runtime_error("CUDA NDDO initial Fock assembly failed");
#endif
}
#ifdef ATV_GPU_HIP
void NddoWorkspace::diagonalize(cudaStream_t stream) {
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(c, f, static_cast<std::size_t>(n) * n * sizeof(double),
                        cudaMemcpyDeviceToDevice, stream));
    check_solver(cusolverDnDsyevd(
        solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, c, n,
        eigenvalues, eigen_work, eigen_work_size, &metrics->eigen_info));
}
#endif
void NddoWorkspace::density(cudaStream_t stream) {
    const double two = 2, zero = 0;
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occupied, &two,
                           c, n, c, n, &zero, next, n));
    density_residual(n, p, next, &metrics->density_delta, scratch,
                     scratch_bytes, stream);
#ifdef ATV_GPU_HIP
    std::swap(p, next);
#else
    // Graph nodes bind both addresses once, including the next residual.
    ATV_CUDA_CHECK(cudaMemcpyAsync(p, next, sizeof(double) * n * n,
                                   cudaMemcpyDeviceToDevice, stream));
#endif
}
namespace {
// The nuclear attraction is exactly the ss column of the two-center
// Coulomb operator times -Z. Sum J[P-Z] before adding the local terms.
template <bool Initialize>
__global__ void response_blocks(int n, const NDDOAtom* atoms, double* charge,
                                double* fock) {
    const auto& a = atoms[blockIdx.x];
    const int k = threadIdx.x;
    if (k >= a.n_orbitals * a.n_orbitals)
        return;
    const int i = k % a.n_orbitals, j = k / a.n_orbitals;
    const int index = (a.first_ao + j) * n + a.first_ao + i;
    if constexpr (Initialize) {
        fock[index] = 0.;
        if (k == 0)
            charge[index] -= a.core_charge;
    } else if (i == j) {
        fock[index] += i == 0 ? a.uss : a.upp;
    }
}

} // namespace
void NddoWorkspace::fock(const cuda::Frame& frame, cudaStream_t stream,
                         const double* projector) {
    // The projector argument is chosen at capture, independently of device data.
    if (projector) {
        const auto bytes = sizeof(double) * n * n;
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(f, h, bytes, cudaMemcpyDeviceToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(next, projector, bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        response_blocks<true><<<n_atoms, 32, 0, stream>>>(n, atoms, next, f);
        ATV_CUDA_CHECK(cudaGetLastError());
    } else {
        one_center_fock(n_atoms, n, atoms, h, p, p, f, stream, 0.5);
    }
    two_center_fock(
        n_atoms, n, atoms, reinterpret_cast<const double*>(frame.atoms.x),
        reinterpret_cast<const double*>(frame.atoms.y),
        reinterpret_cast<const double*>(frame.atoms.z), projector ? next : p,
        projector ? projector : p, f, &metrics->pair_error, stream, 0.5);
    if (projector) {
        response_blocks<false><<<n_atoms, 32, 0, stream>>>(n, atoms, next, f);
        ATV_CUDA_CHECK(cudaGetLastError());
        one_center_fock(n_atoms, n, atoms, f, projector, projector, f, stream,
                        0.5);
    }
}
void NddoWorkspace::check(cudaStream_t stream) {
    electronic_energy(n, p, h, f, &metrics->energy, scratch, scratch_bytes,
                      stream);
    energy_metrics<<<1, 1, 0, stream>>>(metrics);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void NddoWorkspace::record_energy(double energy) {
    result.total_energy_ev = energy;
    result.electronic_energy_hartree = energy * units::kEvInHartree;
    result.heat_of_formation_kcal_mol =
        (energy - sum_eisol) * ATV::semiempirical::kAm1EvToKcalMol
        + sum_atomic_heat;
}
void NddoWorkspace::stage(cudaStream_t stream) {
    // Only the two transaction buffers may rotate outside the graph.
    ATV_CUDA_CHECK(cudaMemcpyAsync(pending_p, p, sizeof(double) * n * n,
                                   cudaMemcpyDeviceToDevice, stream));
    pending = true;
}
void NddoWorkspace::commit() noexcept {
    if (pending) {
        std::swap(accepted_p, pending_p);
        accepted = true;
        pending = false;
    }
}
#ifndef ATV_GPU_HIP
namespace {
__global__ void orbital_response(int occupied, int virtuals,
                                 const double* energies, double* mixing) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= occupied * virtuals)
        return;
    // Same minimum gap in eV as CPU pseudo-diagonalization.
    const double gap =
        energies[occupied + k % virtuals] - energies[k / virtuals];
    mixing[k] = energies[occupied] - energies[occupied - 1] >= 0.5
                    ? -mixing[k] / gap
                    : 0.;
}

__global__ void finish_rotation(NddoMetrics* m,
                                cudaGraphConditionalHandle loop) {
    ++m->rotations;
    const double delta = m->rotation_delta;
    m->rotation_error = m->pair_error || !isfinite(delta);
    const bool contracting =
        !m->rotation_error && delta <= m->previous_rotation;
    const bool more = contracting && delta > 1.e-14 && m->rotations < 24;
    m->use_rotation = more || (contracting && delta <= 1.e-14);
    cudaGraphSetConditional(loop, more);
    m->previous_rotation = delta;
}

__global__ void select_projector(int size, double* force_p,
                                 const double* candidate,
                                 const double* accepted, const NddoMetrics* m) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < size)
        force_p[k] = m->use_rotation ? candidate[k] : accepted[k];
}
} // namespace

void NddoWorkspace::rotate(const cuda::Frame& frame, cudaStream_t stream,
                           cudaGraphConditionalHandle loop) {
    // Fixed reference orbitals. Reuse the SCF scratch for F Cocc, the
    // virtual-occupied amplitudes and the response-corrected projector.
    fock(frame, stream, force_p);
    const int nv = n - occupied;
    const double* virt = c + n * occupied;
    const double one = 1, zero = 0, two = 2;
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, occupied, n, &one,
                           f, n, c, n, &zero, next, n));
    check_blas(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, nv, occupied, n,
                           &one, virt, n, next, n, &zero, f, nv));
    orbital_response<<<grid_size(occupied * nv), kDefaultBlock, 0, stream>>>(
        occupied, nv, eigenvalues, f);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(next, c, sizeof(double) * n * occupied,
                                   cudaMemcpyDeviceToDevice, stream));
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, occupied, nv,
                           &one, virt, n, f, nv, &one, next, n));
    check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occupied, &two,
                           next, n, next, n, &zero, f, n));
    density_residual(n, force_p, f, &metrics->rotation_delta, scratch,
                     scratch_bytes, stream);
    finish_rotation<<<1, 1, 0, stream>>>(metrics, loop);
    ATV_CUDA_CHECK(cudaGetLastError());
    select_projector<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(
        n * n, force_p, f, p, metrics);
    ATV_CUDA_CHECK(cudaGetLastError());
}
#endif
void NddoWorkspace::compute_forces(const cuda::Frame& frame,
                                   cudaStream_t stream) {
    forces_valid = false;
    if (!frame.atoms.fx || !frame.atoms.fy || !frame.atoms.fz
        || !frame.force_fault)
        throw std::invalid_argument(
            "CUDA NDDO forces require Frame force storage");
#ifndef ATV_GPU_HIP
    if (occupied < n) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(force_p, p, sizeof(double) * n * n,
                                       cudaMemcpyDeviceToDevice, stream));
    }
    ATV_CUDA_CHECK(cudaGraphLaunch(response_graph, stream));
#else
    const double* projector = p;
    pair_forces(n_atoms, n, atoms,
                reinterpret_cast<const double*>(frame.atoms.x),
                reinterpret_cast<const double*>(frame.atoms.y),
                reinterpret_cast<const double*>(frame.atoms.z), projector,
                forces, &metrics->pair_error, stream);
#endif
    forces_valid = true;
}
void NddoWorkspace::publish(cuda::Frame& frame, cudaStream_t stream,
                            bool accumulate) {
    atomic_charges(n_atoms, n, atoms, p, charges, stream);
    publish_result<<<grid_size(n_atoms), kDefaultBlock, 0, stream>>>(
        n_atoms, charges, metrics, forces_valid ? forces : nullptr, frame,
        accumulate);
    ATV_CUDA_CHECK(cudaGetLastError());
    results_on_host = false;
    // Nested evaluations share the parent's sticky fault and retrieval.
    if (accumulate)
        return;
    // Standalone calls report failures before downloading the result.
    if (forces_valid)
        ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics,
                                       sizeof(NddoMetrics),
                                       cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (forces_valid
        && (host_metrics->pair_error || host_metrics->rotation_error)) {
        forces_valid = false;
        throw std::runtime_error("CUDA NDDO analytic force assembly failed");
    }
}
void NddoWorkspace::download(cudaStream_t stream) {
    if (!result.converged || results_on_host)
        return;
    if (forces_valid)
        result.forces_ev_a.resize(3 * static_cast<std::size_t>(n_atoms));
    if (!stream) {
        ATV_CUDA_CHECK(cudaMemcpy(result.mulliken_charges.data(), charges,
                                  n_atoms * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        if (forces_valid)
            ATV_CUDA_CHECK(
                cudaMemcpy(result.forces_ev_a.data(), forces,
                           result.forces_ev_a.size() * sizeof(double),
                           cudaMemcpyDeviceToHost));
        results_on_host = true;
        return;
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(result.mulliken_charges.data(), charges,
                                   n_atoms * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    if (forces_valid)
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(result.forces_ev_a.data(), forces,
                            result.forces_ev_a.size() * sizeof(double),
                            cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    results_on_host = true;
}
std::string NddoStep::name() const {
    static const char* names[] = {"nddo_diagonalize", "nddo_density",
                                  "nddo_fock", "nddo_check"};
    return names[static_cast<int>(phase_)];
}
void NddoStep::launch(const cuda::LaunchContext& ctx) {
#ifndef ATV_GPU_HIP
    // The graph already ran the physical stages. Expose the corresponding
    // check to later components in this slot without recomputing the SCF.
    if (work_.checks) {
        if (phase_ == ATV::nddo::Phase::check && ctx.runtime.loop.metrics)
            work_.checks[ctx.step].publish(*ctx.runtime.loop.metrics);
        return;
    }
#endif
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    switch (phase_) {
    case ATV::nddo::Phase::diagonalize:
        work_.diagonalize(stream);
        break;
    case ATV::nddo::Phase::density:
        work_.density(stream);
        break;
    case ATV::nddo::Phase::fock:
        work_.fock(ctx.frame, stream);
        break;
    case ATV::nddo::Phase::check:
        work_.check(stream);
        break;
    default:
        throw std::logic_error("Invalid NDDO physical stage");
    }
}
void NddoWorkspace::retrieve_metrics(const cuda::Context& ctx) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics, sizeof(NddoMetrics),
                                   cudaMemcpyDeviceToHost, stream));
    if (cuda::EventRing* ring = ctx.profile)
        ring->count(Metric::bytes_d2h, sizeof(NddoMetrics));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
}
Verdict NddoConverged::verdict(const cuda::LoopState& state) {
#ifdef ATV_GPU_HIP
    work_.retrieve_metrics(state.runtime);
#endif
    const auto& m = *work_.host_metrics;
#ifdef ATV_GPU_HIP
    work_.result.iterations = static_cast<int>(state.iteration) + 1;
#else
    work_.result.iterations = m.iterations;
#endif
    if (state.runtime.loop.metrics)
        m.publish(*state.runtime.loop.metrics);
#ifndef ATV_GPU_HIP
    // Budget exhaustion also returns Stop, with a valid final iterate.
    if (m.valid)
        work_.record_energy(m.energy);
    return m.verdict;
#else
    if (m.pair_error || m.eigen_info || !std::isfinite(m.energy)
        || !std::isfinite(m.density_delta) || std::isnan(m.energy_delta))
        return Verdict::Stop;
    work_.record_energy(m.energy);
    return m.density_delta <= density_tol && m.energy_delta <= energy_tol
               ? Verdict::Converged
               : Verdict::Continue;
#endif
}
} // namespace ATV::cuda::semiempirical::internal
