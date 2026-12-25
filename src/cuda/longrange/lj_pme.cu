/// Dispersion PPPM after LAMMPS src/KSPACE/pppm_disp.cpp (poisson_ik,
/// fieldforce) and pair_lj_long_coul_long.cpp (compute),
/// c7ae612a9497437412cb787b78769570f48653dd.
/// LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
#include "../potentials/internal/screened_pair.cuh"
#include "atomiverse/cuda/longrange/lj_pme.cuh"
#include "pme_stencil.cuh"
#include <atomiverse/cuda/device/compat/cufft.h>

namespace ATV::cuda {
namespace {
using longrange::PppmHalfMode;
using Complex = cufftDoubleComplex;
struct Coeff {
    double lj3, lj4;
};
struct Dispersion {
    const Coeff* table;
    int width;
    const int* type;
    double alpha;
    using Param = tile::TypedLJ::Param;
    __device__ Param param(int row) const { return {type[row]}; }
    __device__ static Param shfl(Param p, int lane) {
        return tile::TypedLJ::shfl(p, lane);
    }
    __device__ static tile::Contribution
    screened(force_t r2, double alpha, force_t scale, const Coeff& c) {
        auto t = longrange::internal::lj_screened(r2, alpha, scale, c);
        return {force_t(t.fpair), force_t(t.energy)};
    }
    __device__ tile::Contribution pair(force_t r2, Param a, Param b) const {
        return screened(r2, alpha, 1,
                        table[std::size_t(a.type) * width + b.type]);
    }
};
struct Mesh {
    int k[3], order, points, modes, channels;
    double alpha, gf[7], self, zero;
};
struct Revision {
    unsigned long long value;
    bool dirty;
};
struct Stencil {
    int offset[3][7];
    force_t weight[3][7];
};

__global__ void refresh(Box cell, Revision* rev, double cutoff,
                        ForceFault* fault) {
    auto box = cell.current();
    if (!box.ortho
        || !(box.length(0) > 2 * cutoff && box.length(1) > 2 * cutoff
             && box.length(2) > 2 * cutoff)
        || !isfinite(box.volume()))
        raise_force_fault(fault, ForceFault::kConversion, 0);
    if (rev) {
        rev->dirty = rev->value != box.revision;
        rev->value = box.revision;
    }
}
__global__ void influence(Box cell, Mesh m, const Revision* rev,
                          PppmHalfMode* modes) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (!rev->dirty || j >= m.modes)
        return;
    const auto box = cell.current();
    const double lengths[] = {box.length(0), box.length(1), box.length(2)};
    const int nz = m.k[2] / 2 + 1;
    const int index[] = {j / nz / m.k[1], j / nz % m.k[1], j % nz};
    modes[j] = longrange::internal::lj_half_mode(index, m.k, lengths, m.alpha,
                                                 m.order, m.gf);
}

__global__ void map_sites(Box cell, Mesh m, Frame::Atoms atoms, int n,
                          Stencil* sites, ForceFault* fault) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const auto box = cell.current();
    const double r[] = {atoms.x[i], atoms.y[i], atoms.z[i]};
    int stride = 1;
    for (int d = 2; d >= 0; --d) {
        double s = r[d] / box.length(d);
        if (!isfinite(s)) {
            // Keep all subsequent grid indices in range until the driver
            // consumes the fault at the run boundary.
            raise_force_fault(fault, ForceFault::kConversion, i);
            s = 0;
        }
        force_t deriv[7], weight[7];
        const int base = kernels::mesh_stencil<0, true>((s - floor(s)) * m.k[d],
                                                        m.order, weight, deriv);
        for (int a = 0; a < m.order; ++a) {
            sites[i].offset[d][a] =
                kernels::wrap_idx(base + a, m.k[d]) * stride;
            sites[i].weight[d][a] = weight[a];
        }
        stride *= m.k[d];
    }
}

// One warp owns one atom. Consecutive lanes visit consecutive z points.
// The inverse interpolates with exactly the same wrapped stencil as the spread.
template <bool Gather>
__global__ void interpolate(Mesh m, Frame::Atoms atoms, int n,
                            const Stencil* sites, const double* weights,
                            double* field, ForceFault* fault) {
    auto group = warp::subgroup();
    const int i = blockIdx.x * warp::subgroups_per_block(kDefaultBlock)
                  + threadIdx.x / warp::kSubgroupSize;
    if (i >= n)
        return;
    const auto& s = sites[i];
    const int p = m.order;
    double f[3] = {};
    for (int t = group.thread_rank(); t < p * p * p; t += warp::kSubgroupSize) {
        const int x = t / p / p, y = t / p % p, z = t % p;
        const int j = s.offset[0][x] + s.offset[1][y] + s.offset[2][z];
        const double w =
            double(s.weight[0][x]) * s.weight[1][y] * s.weight[2][z];
        for (int a = 0; a < m.channels; ++a) {
            const double v =
                w * weights[std::size_t(atoms.type[i]) * m.channels + a];
            if (!v)
                continue;
            if constexpr (Gather) {
                for (int d = 0; d < 3; ++d)
                    f[d] += v * field[std::size_t(3 * a + d) * m.points + j];
            } else
                atomicAdd(field + std::size_t(a) * m.points + j, v);
        }
    }
    if constexpr (Gather) {
        for (int d = 0; d < 3; ++d)
            f[d] = warp::reduce(group, f[d],
                                [](double x, double y) { return x + y; });
        if (group.thread_rank() == 0) {
            add_force_owned(atoms.fx, i, force_t(f[0]), fault);
            add_force_owned(atoms.fy, i, force_t(f[1]), fault);
            add_force_owned(atoms.fz, i, force_t(f[2]), fault);
        }
    }
}

// One thread contracts all channel pairs for one frequency. cuFFT uses
// unnormalized transforms, so the fields need only the physical 1/V.
__global__ void contract(Box cell, Mesh m, const PppmHalfMode* modes,
                         const double* coupling, const Complex* rho,
                         Complex* gradient, double* partial) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0, v[6] = {};
    if (j < m.modes) {
        const auto& mode = modes[j];
        const double inv = 1 / cell.current().volume();
        double norm = 0;
        for (int a = 0; a < m.channels; ++a) {
            Complex phi{};
            if (coupling) {
                for (int b = 0; b < m.channels; ++b) {
                    const double c = coupling[std::size_t(a) * m.channels + b];
                    const Complex r = rho[std::size_t(b) * m.modes + j];
                    phi.x += c * r.x;
                    phi.y += c * r.y;
                }
            } else
                phi = rho[std::size_t(m.channels - 1 - a) * m.modes + j];
            const Complex r = rho[std::size_t(a) * m.modes + j];
            norm += r.x * phi.x + r.y * phi.y;
            if (gradient)
                for (int d = 0; d < 3; ++d) {
                    const double k = mode.ik[d] * inv;
                    gradient[std::size_t(3 * a + d) * m.modes + j] = {
                        k * phi.y, -k * phi.x};
                }
        }
        const int z = j % (m.k[2] / 2 + 1);
        const double w = (z == 0 || 2 * z == m.k[2] ? .5 : 1.) * inv * norm;
        e = w * mode.green;
        for (int d = 0; d < 6; ++d)
            v[d] = w * mode.virial[d];
    }
    if (partial)
        internal::tally<true, kDefaultBlock>(e, v, partial, gridDim.x,
                                             blockIdx.x);
}
__global__ void finish(Box cell, Mesh m, const double* partial, int blocks,
                       EnergyTerm energy, acc_t* stress) {
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage tmp;
    const int d = blockIdx.x;
    double sum = 0;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x)
        sum += partial[std::size_t(d) * blocks + i];
    sum = Reduce(tmp).Sum(sum);
    if (threadIdx.x == 0) {
        if (d <= 3)
            sum += m.zero / cell.current().volume();
        if (!d) {
            if (energy)
                energy.add(sum + m.self);
        } else
            stress[d - 1] += sum;
    }
}
void check_fft(cufftResult result) {
    if (result != CUFFT_SUCCESS)
        throw std::runtime_error("PairLJPME: cuFFT error "
                                 + std::to_string(int(result)));
}
} // namespace

struct PairLJPME::State {
    internal::ScreenedExceptions exceptions;
    internal::ClusterTileEngine<Dispersion> tiles;
    Coeff* coeff = nullptr;
    Mesh mesh{};
    Revision* revision = nullptr;
    PppmHalfMode* spectral = nullptr;
    Stencil* sites = nullptr;
    double *weights = nullptr, *coupling = nullptr, *field = nullptr,
           *partial = nullptr;
    Complex *rho = nullptr, *gradient = nullptr;
    cufftHandle forward{}, inverse{};
    ~State() {
        if (forward)
            cufftDestroy(forward);
        if (inverse)
            cufftDestroy(inverse);
        cudaFree(coeff);
        cudaFree(revision);
        cudaFree(spectral);
        cudaFree(sites);
        cudaFree(weights);
        cudaFree(coupling);
        cudaFree(field);
        cudaFree(partial);
        cudaFree(rho);
        cudaFree(gradient);
    }
    void plan(int n, cudaStream_t stream) {
        auto& m = mesh;
        const std::size_t batch = m.channels;
        ATV_CUDA_CHECK(device_malloc(&sites, n * sizeof(Stencil)));
        ATV_CUDA_CHECK(device_malloc(&revision, sizeof(Revision)));
        ATV_CUDA_CHECK(
            device_malloc(&spectral, m.modes * sizeof(PppmHalfMode)));
        ATV_CUDA_CHECK(
            device_malloc(&field, 3 * batch * m.points * sizeof(double)));
        ATV_CUDA_CHECK(
            device_malloc(&partial, 7 * grid_size(m.modes) * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&rho, batch * m.modes * sizeof(Complex)));
        ATV_CUDA_CHECK(
            device_malloc(&gradient, 3 * batch * m.modes * sizeof(Complex)));
        int half[] = {m.k[0], m.k[1], m.k[2] / 2 + 1};
        check_fft(cufftPlanMany(&forward, 3, m.k, m.k, 1, m.points, half, 1,
                                m.modes, CUFFT_D2Z, m.channels));
        check_fft(cufftPlanMany(&inverse, 3, m.k, half, 1, m.modes, m.k, 1,
                                m.points, CUFFT_Z2D, 3 * m.channels));
        check_fft(cufftSetStream(forward, stream));
        check_fft(cufftSetStream(inverse, stream));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(revision, 0xff, sizeof(Revision), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(
            field, 0, batch * m.points * sizeof(double), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(
            gradient, 0, 3 * batch * m.modes * sizeof(Complex), stream));
        check_fft(cufftExecD2Z(forward, field, rho));
        check_fft(cufftExecZ2D(inverse, gradient, field));
    }
};

PairLJPME::PairLJPME(PairLJPME&&) noexcept = default;
PairLJPME::~PairLJPME() = default;
PairLJPME::PairLJPME(std::vector<LJTypeCoeff> rows, double cutoff, double alpha,
                     std::array<int, 3> mesh, int order, longrange::LJMix mix,
                     longrange::LJPart part, std::array<double, 3> special)
    : Pair(cutoff), table_(rows, cutoff), alpha_(alpha), mesh_(mesh),
      order_(order), mix_(mix), part_(part), special_(special) {
    cross_ = longrange::internal::resolve_lj_table(table_, rows, cutoff, alpha,
                                                   mesh, order, mix, special);
}
void PairLJPME::build(const BuildContext& ctx) {
    const std::string who = "cuda::PairLJPME";
    const auto& box = ctx.runtime.host_box;
    if (!box.ortho || !std::isfinite(box.volume())
        || !(box.length(0) > 2 * cutoff_ && box.length(1) > 2 * cutoff_
             && box.length(2) > 2 * cutoff_))
        throw std::invalid_argument(
            who + ": require orthorhombic lengths > twice the cutoff");
    auto types = internal::host_types(ctx.frame, who);
    if (types.empty())
        throw std::invalid_argument(who + ": empty Frame");
    const int nt = table_.n_types();
    std::vector<int> counts(nt), occupied;
    for (int t : types) {
        if (t >= nt || !table_(t, t).cut_lj)
            throw std::invalid_argument(
                who + ": supply a diagonal row for each type");
        ++counts[t];
    }
    for (int t = 0; t < nt; ++t)
        if (counts[t])
            occupied.push_back(t);
    state_ = std::make_unique<State>();
    auto& s = *state_;
    if (part_ != longrange::LJPart::real) {
        longrange::internal::LJChannels mix;
        mix.resolve(table_, occupied, counts, mix_, cross_, alpha_);
        internal::upload_rows(s.weights, mix.weights);
        internal::upload_rows(s.coupling, mix.coupling);
        auto& m = s.mesh;
        std::copy(mesh_.begin(), mesh_.end(), m.k);
        m.order = order_;
        m.alpha = alpha_;
        m.channels = mix.channels;
        m.self = mix.self;
        m.zero = mix.zero;
        m.points = m.k[0] * m.k[1] * m.k[2];
        m.modes = m.k[0] * m.k[1] * (m.k[2] / 2 + 1);
        longrange::pppm_gf_b_fill(order_, m.gf);
        s.plan(ctx.frame.n_atoms(),
               static_cast<cudaStream_t>(ctx.runtime.stream));
    }
    if (part_ != longrange::LJPart::reciprocal) {
        std::vector<Coeff> coeff;
        for (const auto& c : table_.pairs())
            coeff.push_back({c.lj3, c.lj4});
        internal::upload_rows(s.coeff, coeff);
        const double lj[] = {1, special_[0], special_[1], special_[2]},
                     unit[] = {1, 1, 1, 1};
        s.exceptions.build(ctx.frame, types, nt, lj, unit, who, false);
        s.tiles.build(ctx, {s.coeff, nt, ctx.frame.atoms.type, alpha_},
                      s.exceptions.blocks());
        s.exceptions.publish(ctx);
    }
}
void PairLJPME::compute(const LaunchContext& ctx) {
    auto& s = *state_;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto box = ctx.runtime.host_box;
    auto& f = ctx.frame;
    const auto energy =
        energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested);
    auto* stress = ctx.stress_requested ? f.scalars->stress : nullptr;
    refresh<<<1, 1, 0, stream>>>(box, s.revision, cutoff_, f.force_fault);
    if (s.coeff && internal::screened_pair_ready(ctx, "lj/pme")) {
        const force_t cut2 = force_t(cutoff_ * cutoff_);
        auto run = [&](auto e, auto v) {
            constexpr bool E = decltype(e)::value, V = decltype(v)::value;
            s.tiles.tiles<E, V>(ctx, cut2);
            s.exceptions.launch<E, V, Dispersion>(ctx, s.tiles, s.coeff, alpha_,
                                                  cut2);
            s.tiles.reduce<E, V>(ctx, energy, stress);
        };
        using T = std::true_type;
        using F = std::false_type;
        if (ctx.energy_requested && stress)
            run(T{}, T{});
        else if (ctx.energy_requested)
            run(T{}, F{});
        else if (stress)
            run(F{}, T{});
        else
            run(F{}, F{});
    }
    if (s.revision) {
        const auto& m = s.mesh;
        const int n = f.n_atoms(), blocks = grid_size(m.modes);
        const int groups =
            grid_size(n, warp::subgroups_per_block(kDefaultBlock));
        influence<<<blocks, kDefaultBlock, 0, stream>>>(box, m, s.revision,
                                                        s.spectral);
        ATV_CUDA_CHECK(cudaMemsetAsync(
            s.field, 0, std::size_t(m.channels) * m.points * sizeof(double),
            stream));
        map_sites<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            box, m, f.atoms, n, s.sites, f.force_fault);
        interpolate<false><<<groups, kDefaultBlock, 0, stream>>>(
            m, f.atoms, n, s.sites, s.weights, s.field, f.force_fault);
        check_fft(cufftExecD2Z(s.forward, s.field, s.rho));
        contract<<<blocks, kDefaultBlock, 0, stream>>>(
            box, m, s.spectral, s.coupling, s.rho,
            ctx.forces_requested ? s.gradient : nullptr,
            (energy || stress) ? s.partial : nullptr);
        if (energy || stress)
            finish<<<stress ? 7 : 1, kDefaultBlock, 0, stream>>>(
                box, m, s.partial, blocks, energy, stress);
        if (ctx.forces_requested) {
            check_fft(cufftExecZ2D(s.inverse, s.gradient, s.field));
            interpolate<true><<<groups, kDefaultBlock, 0, stream>>>(
                m, f.atoms, n, s.sites, s.weights, s.field, f.force_fault);
        }
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}
void PairLJPME::destroy(const DestroyContext& ctx) {
    if (state_)
        state_->exceptions.retract(ctx);
    state_.reset();
}
} // namespace ATV::cuda
