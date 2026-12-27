#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/supercell.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#include "atomiverse/cuda/vibration/internal/phonon.h"
#include "dense_spectrum.cuh"
#include <cfloat>

namespace ATV::cuda::vib::internal {
namespace {
using namespace cpu::vib;

void check_cell(const cpu::Frame& unit, int na, int nb, int nc) {
    if (na < 1 || nb < 1 || nc < 1 || unit.nlocal() < 1
        || unit.nlocal() > 15446 / na / nb / nc)
        throw std::invalid_argument(
            "Phonon: need 1..15446 supercell atoms for the dense index range");
    if (!unit.box.is_orthorhombic() || !(unit.box.volume() > 0)
        || unit.box.periodic() != std::array{true, true, true})
        throw std::invalid_argument(
            "CUDA Phonon requires a periodic orthorhombic cell");
}

// One workspace per public call. Nothing on the device outlives the result.
struct Spectrum {
    cusolverDnHandle_t handle = nullptr;
    cusolverDnParams_t params = nullptr;
    std::vector<void*> buffers;
    Spectrum() = default;
    Spectrum(const Spectrum&) = delete;
    ~Spectrum() {
        if (params)
            cusolverDnDestroyParams(params);
        if (handle)
            cusolverDnDestroy(handle);
        for (void* p : buffers)
            cudaFree(p);
    }
    template <class T>
    T* reserve(size_t count) {
        if (!count)
            return nullptr;
        auto& p = buffers.emplace_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&p, count * sizeof(T)));
        return static_cast<T*>(p);
    }
    double* prepare(const cpu::Frame& unit, cudaStream_t stream) {
        solver_check(cusolverDnCreate(&handle));
        solver_check(cusolverDnSetStream(handle, stream));
        std::vector<double> masses(unit.nlocal());
        auto z = unit.span(kAtom_atomic_number);
        for (int i = 0; i < unit.nlocal(); ++i)
            masses[i] = mass_amu(z[i]);
        auto* m = reserve<double>(masses.size());
        ATV_CUDA_CHECK(cudaMemcpy(m, masses.data(),
                                  masses.size() * sizeof(double),
                                  cudaMemcpyHostToDevice));
        return m;
    }
};

__global__ void inverse_mass(double* mass, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        mass[i] = 1.0 / sqrt(mass[i]);
}
__global__ void wavenumbers(double* values, int count, double scale,
                            int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        double v = values[i];
        if (!isfinite(v))
            atomicExch(fault, 1);
        values[i] = copysign(sqrt(fabs(v)) * scale, v);
    }
}

__device__ double3 force(BoxGeometry<double> box, potentials::LJKernel lj,
                         double3 r, int axis, double h, int* fault) {
    r.x += axis == 0 ? h : 0;
    r.y += axis == 1 ? h : 0;
    r.z += axis == 2 ? h : 0;
    box.min_image(r.x, r.y, r.z);
    double rr = r.x * r.x + r.y * r.y + r.z * r.z;
    if (rr >= lj.cutoff())
        return {};
    double f = lj.raw(rr, 0., 0.).fpair;
    if (!isfinite(f)) {
        atomicExch(fault, 1);
        return {};
    }
    return {f * r.x, f * r.y, f * r.z};
}

// One warp per i slot, lanes cover j slots. The list is full. A pair
// contributes K to both diagonal blocks and -K to both off-diagonals.
__global__ void springs(PairList list, BoxGeometry<double> box,
                        potentials::LJKernel lj, int n, double h, bool refine,
                        double* matrix, int* fault) {
    int slot = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int ci = slot / 32;
    if (ci >= list.num_clusters)
        return;
    int i = list.cl_orig_index[slot];
    if (i < 0)
        return;
    for (int p = list.cl_row_ptr[ci]; p < list.cl_row_ptr[ci + 1]; ++p) {
        if (!(openmm_mask_jbits(list.cl_mask, p, slot % 32) & (1u << lane)))
            continue;
        int t = 32 * list.cl_col_idx[p] + lane;
        int j = list.cl_orig_index[t];
        if (j <= i)
            continue;
        double3 r{double(list.cl_x[slot]) - list.cl_x[t],
                  double(list.cl_y[slot]) - list.cl_y[t],
                  double(list.cl_z[slot]) - list.cl_z[t]};
        box.min_image(r.x, r.y, r.z);
        if (r.x == 0 && r.y == 0 && r.z == 0) {
            atomicExch(fault, 1);
            continue;
        }
        for (int a = 0; a < 3; ++a) {
            double k[3] = {};
            for (int s = refine ? 2 : 1; s >= 1; --s) {
                double d = h * s;
                auto minus = force(box, lj, r, a, -d, fault);
                auto plus = force(box, lj, r, a, d, fault);
                double diff[] = {minus.x - plus.x, minus.y - plus.y,
                                 minus.z - plus.z};
                for (int b = 0; b < 3; ++b) {
                    double x = diff[b] / (2 * d);
                    k[b] = refine && s == 1 ? x + (x - k[b]) / 3 : x;
                }
            }
            for (int b = 0; b < 3; ++b) {
                int u = (3 * i + a) * n + b, v = (3 * j + a) * n + b;
                atomicAdd(matrix + u + 3 * i, k[b]);
                atomicAdd(matrix + v + 3 * j, k[b]);
                matrix[u + 3 * j] = -k[b];
                matrix[v + 3 * i] = -k[b];
            }
        }
    }
}
__global__ void transpose_modes(const double* vectors, double* modes, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n)
        modes[i * n + j] = vectors[j * n + i];
}

class CrystalPass final : public Driver<ATV::vib::Phase> {
    void validate_components() const override {}

  public:
    void solve(cpu::Frame& frame, PhononResult& out, double step, bool refine,
               potentials::LJKernel lj, NeighborList& list) {
        set_units("metal");
        set_neighbor_ref(list);
        build();
        setup_pass(frame);
        auto& ctx = backend_->context();
        auto stream = static_cast<cudaStream_t>(ctx.stream);
        Spectrum ws;
        int atoms = frame.nlocal(), n = 3 * atoms;
        auto mass = ws.prepare(frame, stream);
        auto matrix = ws.reserve<double>(n * n);
        auto vectors = ws.reserve<double>(n * n);
        auto modes = ws.reserve<double>(n * n);
        auto values = ws.reserve<double>(n);
        auto status = ws.reserve<int>(2);
        int lwork;
        solver_check(cusolverDnDsyevd_bufferSize(
            ws.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n,
            vectors, n, values, &lwork));
        auto work = ws.reserve<double>(lwork);
        backend_->prepare_run();
        list.initialize_forces(
            {ctx, backend_->frame(), slot_of(ATV::vib::Phase::force), 0});
        const auto& pairs = *ctx.md.pair_list;
        ATV_CUDA_CHECK(cudaMemsetAsync(status, 0, 2 * sizeof(int), stream));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(matrix, 0, n * n * sizeof(double), stream));
        inverse_mass<<<grid_size(atoms), kDefaultBlock, 0, stream>>>(mass,
                                                                     atoms);
        springs<<<pairs.num_clusters * 8, dim3(32, 4), 0, stream>>>(
            pairs, ctx.host_box.as<double>(), lj, n, step, refine, matrix,
            status);
        dim3 grid(grid_size(n, 16), grid_size(n, 16)), tile(16, 16);
        weight<<<grid, tile, 0, stream>>>(matrix, vectors, mass, n);
        solver_check(cusolverDnDsyevd(ws.handle, CUSOLVER_EIG_MODE_VECTOR,
                                      CUBLAS_FILL_MODE_LOWER, n, vectors, n,
                                      values, work, lwork, status + 1));
        transpose_modes<<<grid, tile, 0, stream>>>(vectors, modes, n);
        wavenumbers<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            values, n, nist::au2wavenumber(), status);
        ATV_CUDA_CHECK(cudaGetLastError());
        teardown_pass(frame);
        int errors[2];
        ATV_CUDA_CHECK(
            cudaMemcpy(errors, status, sizeof(errors), cudaMemcpyDeviceToHost));
        if (errors[0] || errors[1])
            throw std::runtime_error("Phonon: overlapping atoms, invalid force "
                                     "or failed diagonalization");
        out.hessian.resize(std::array<size_t, 2>{size_t(n), size_t(n)});
        out.normal_modes.resize(std::array<size_t, 2>{size_t(n), size_t(n)});
        out.frequencies.resize(std::array<size_t, 1>{size_t(n)});
        ATV_CUDA_CHECK(cudaMemcpy(out.hessian.data(), matrix,
                                  n * n * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(out.normal_modes.data(), modes,
                                  n * n * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(out.frequencies.data(), values,
                                  n * sizeof(double), cudaMemcpyDeviceToHost));
    }
};
} // namespace

PhononResult finite_displacements(const cpu::Frame& unit, int na, int nb,
                                  int nc, double step, bool richardson,
                                  potentials::LJKernel lj, double cutoff,
                                  double skin) {
    check_cell(unit, na, nb, nc);
    if (!(cutoff > 0 && cutoff * cutoff >= lj.cutoff() && lj.cutoff() > 0))
        throw std::invalid_argument(
            "Phonon: supply LJCut and a NeighborList covering its cutoff");
    auto frame = expand_supercell(unit, na, nb, nc);
    PhononResult out;
    out.na = na;
    out.nb = nb;
    out.nc = nc;
    out.n_unit = unit.nlocal();
    out.n_atoms = frame.nlocal();
    NeighborList list{cutoff + (richardson ? 2 : 1) * step, skin};
    CrystalPass{}.solve(frame, out, step, richardson, lj, list);
    return out;
}
namespace {
// In a rectangular lattice each nearest translation is one of the eight
// corners bracketing -delta in fractional coordinates.
struct Images {
    int base[3];
    unsigned mask;
};
struct Cell {
    int repeat[3];
    double length[3];
};
__global__ void shortest(Cell cell, int atoms, int count, const double3* xyz,
                         Images* images, int* fault) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    int i = id % atoms, partner = id / atoms;
    int r = partner / atoms;
    auto a = xyz[i], b = xyz[partner % atoms];
    double delta[] = {b.x - a.x, b.y - a.y, b.z - a.z};
    Images rec{};
    double near[3], edge[3], norm = 0, best = 0;
    for (int d = 2; d >= 0; --d) {
        int n = cell.repeat[d], t = r % n;
        r /= n;
        delta[d] += cell.length[d] * t;
        edge[d] = cell.length[d] * n;
        double shift = floor(-delta[d] / edge[d]);
        if (!(fabs(shift) * n < INT_MAX - 2. * n)) {
            images[id] = {};
            atomicExch(fault, 1);
            return;
        }
        rec.base[d] = t + int(shift) * n;
        near[d] = delta[d] + shift * edge[d];
        double x = fmin(fabs(near[d]), fabs(near[d] + edge[d]));
        best += x * x;
        norm += delta[d] * delta[d];
    }
    double bound = sqrt(best) + 64 * DBL_EPSILON * sqrt(norm);
    for (int k = 0; k < 8; ++k) {
        double rr = 0;
        for (int d = 0; d < 3; ++d) {
            double x = near[d] + ((k >> d) & 1) * edge[d];
            rr += x * x;
        }
        if (sqrt(rr) <= bound)
            rec.mask |= 1u << k;
    }
    if (!rec.mask)
        atomicExch(fault, 1);
    images[id] = rec;
}

__global__ void fourier(Cell cell, int atoms, int count, int width,
                        const Images* images, const double* q,
                        const double* hessian, cuDoubleComplex* matrices,
                        size_t total) {
    size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= total)
        return;
    int block = id % count, i = block % atoms, partner = block / atoms,
        j = partner % atoms;
    size_t iq = id / count;
    int n = 3 * atoms;
    auto rec = images[block];
    if (!rec.mask)
        return;
    double re = 0, im = 0;
    for (unsigned bits = rec.mask; bits; bits &= bits - 1) {
        int k = __ffs(bits) - 1;
        double phase = 0;
        for (int d = 0; d < 3; ++d)
            phase +=
                q[3 * iq + d] * (rec.base[d] + ((k >> d) & 1) * cell.repeat[d]);
        double s, c;
        sincos(2 * nist::PI * phase, &s, &c);
        re += c;
        im += s;
    }
    auto dest = matrices + iq * n * n;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double v = hessian[(3 * i + a) * width + 3 * partner + b]
                       / __popc(rec.mask);
            auto& z = dest[(3 * j + b) * n + 3 * i + a];
            atomicAdd(&z.x, v * re);
            atomicAdd(&z.y, v * im);
        }
}

__global__ void hermitize(cuDoubleComplex* matrices, const double* inv, int n,
                          int total) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total)
        return;
    int i = id % n, j = id / n % n;
    if (i < j)
        return;
    auto& x = matrices[id];
    auto y = matrices[id + (i - j) * (n - 1)];
    double w =
        0.5 * nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2 * inv[i / 3] * inv[j / 3];
    x = {(x.x + y.x) * w, (x.y - y.y) * w};
}
} // namespace

PhononDispersionResult dispersion(const PhononDispersion& path,
                                  const PhononResult& result,
                                  const cpu::Frame& unit) {
    check_cell(unit, result.na, result.nb, result.nc);
    const auto width = 3 * unit.nlocal() * result.na * result.nb * result.nc;
    if (result.n_atoms != width / 3 || result.n_unit != unit.nlocal()
        || result.hessian.shape(0) != size_t(width)
        || result.hessian.shape(1) != size_t(width))
        throw std::invalid_argument(
            "PhononDispersion: incompatible unit cell and Hessian dimensions");
    PhononDispersionResult out;
    out.na = result.na;
    out.nb = result.nb;
    out.nc = result.nc;
    out.qfrac = path.qfrac;
    if (out.qfrac.empty()) {
        PhononDispersion defaults;
        defaults.set_diamond_path();
        out.qfrac = std::move(defaults.qfrac);
    }
    int atoms = out.n_atoms_unit = unit.nlocal();
    int n = out.n_branches = 3 * atoms;
    if (out.qfrac.size() > size_t(INT_MAX - 256) / n / n)
        throw std::invalid_argument(
            "PhononDispersion: batch exceeds dense index range");
    int batch = out.qfrac.size(), total = batch * n * n,
        count = atoms * result.n_atoms;
    Cell cell{{out.na, out.nb, out.nc},
              {unit.box.length(0), unit.box.length(1), unit.box.length(2)}};
    const auto x = unit.span(kAtom_x), y = unit.span(kAtom_y),
               z = unit.span(kAtom_z);
    std::vector<double3> xyz(atoms);
    for (int i = 0; i < atoms; ++i)
        xyz[i] = {x[i], y[i], z[i]};
    auto stream = cudaStreamPerThread;
    Spectrum ws;
    auto mass = ws.prepare(unit, stream);
    auto matrices = ws.reserve<cuDoubleComplex>(total);
    auto images = ws.reserve<Images>(count);
    auto coords = ws.reserve<double3>(atoms);
    auto q = ws.reserve<double>(3 * batch);
    auto h = ws.reserve<double>(9 * count);
    auto values = ws.reserve<double>(batch * n);
    auto status = ws.reserve<int>(batch + 1);
    solver_check(cusolverDnCreateParams(&ws.params));
    size_t bytes, host_bytes;
    solver_check(cusolverDnXsyevBatched_bufferSize(
        ws.handle, ws.params, CUSOLVER_EIG_MODE_NOVECTOR,
        CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, matrices, n, CUDA_R_64F, values,
        CUDA_C_64F, &bytes, &host_bytes, batch));
    auto work = ws.reserve<char>(bytes);
    std::vector<char> host(host_bytes);
    ATV_CUDA_CHECK(cudaMemcpyAsync(coords, xyz.data(), atoms * sizeof(double3),
                                   cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(q, out.qfrac.data(),
                                   3 * batch * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(h, result.hessian.data(),
                                   9 * count * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(status, 0, (batch + 1) * sizeof(int), stream));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(matrices, 0, total * sizeof(cuDoubleComplex), stream));
    inverse_mass<<<grid_size(atoms), kDefaultBlock, 0, stream>>>(mass, atoms);
    shortest<<<grid_size(count), kDefaultBlock, 0, stream>>>(
        cell, atoms, count, coords, images, status);
    size_t jobs = size_t(count) * batch;
    fourier<<<(jobs + 255) / 256, 256, 0, stream>>>(
        cell, atoms, count, 3 * result.n_atoms, images, q, h, matrices, jobs);
    hermitize<<<grid_size(total), kDefaultBlock, 0, stream>>>(matrices, mass, n,
                                                              total);
    solver_check(cusolverDnXsyevBatched(
        ws.handle, ws.params, CUSOLVER_EIG_MODE_NOVECTOR,
        CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, matrices, n, CUDA_R_64F, values,
        CUDA_C_64F, work, bytes, host.data(), host_bytes, status + 1, batch));
    wavenumbers<<<grid_size(batch * n), kDefaultBlock, 0, stream>>>(
        values, batch * n, nist::au2wavenumber(), status);
    ATV_CUDA_CHECK(cudaGetLastError());
    std::vector<int> errors(batch + 1);
    std::vector<double> frequencies(batch * n);
    ATV_CUDA_CHECK(cudaMemcpyAsync(errors.data(), status,
                                   errors.size() * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(frequencies.data(), values,
                                   frequencies.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int error : errors)
        if (error)
            throw std::runtime_error(
                "PhononDispersion: invalid image or failed eigensolve");
    for (int i = 0; i < batch; ++i)
        out.frequencies_cm.emplace_back(frequencies.begin() + i * n,
                                        frequencies.begin() + (i + 1) * n);
    return out;
}
} // namespace ATV::cuda::vib::internal
