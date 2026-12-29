#include "atomiverse/core/ewald_2d.h"
#include "atomiverse/core/longrange_math.h"
#include "atomiverse/cuda/potentials/ewald_2d.cuh"
#include "internal/cluster_tile.cuh"

namespace ATV::cuda
{
namespace
{
struct Mode
{
    double x, y, t, weight, strain;
};
struct Factor
{
    double real, imag;
};
struct Force
{
    double x, y, z;
};

// Reconstruct once per launch so tiles, phases and moments see the same z.
__global__ void unwrap_z(Frame::Atoms a, int n, double height, pos_t* z)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        z[i] = static_cast<double>(a.z[i]) + height * a.image[3 * i + 2];
}

// One block per (G,t). Neutrality lets the G=0 block subtract q before
// summing, retaining the small real part even when cos(u) rounds to 1.
template <bool Zero>
__global__ void structure(Frame::Atoms a, int n, const Mode* modes, Factor* sums)
{
    constexpr int block = 128;
    const Mode k = modes[blockIdx.x];
    using Values = ::cuda::std::array<double, 2>;
    Values v{};
    for (int i = threadIdx.x; i < n; i += block)
    {
        const double u = k.t * (static_cast<double>(a.z[i]) - a.z[0]);
        double s = 0;
        double c = 0;
        sincos(Zero ? u : k.x * a.x[i] + k.y * a.y[i] + u, &s, &c);
        if constexpr (Zero)
        {
            const double h = sin(.5 * u);
            c = -2 * h * h;
        }
        v[0] += a.charge[i] * c;
        v[1] += a.charge[i] * s;
    }
    using Reduce = cub::BlockReduce<Values, block>;
    __shared__ typename Reduce::TempStorage tmp;
    auto sum = Reduce(tmp).Reduce(v, SumComponents<double, 2>{});
    if (threadIdx.x == 0)
        sums[blockIdx.x] = {sum[0], sum[1]};
}

template <bool Virial>
__global__ void planar(const Mode* modes, const Factor* sums, int count, acc_t* partial, int stride, int offset)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    double w[6] = {};
    if (i < count)
    {
        const auto k = modes[i];
        const auto f = sums[i];
        e = k.weight * (f.real * f.real + f.imag * f.imag);
        if constexpr (Virial)
        {
            w[0] = e * (1 - k.x * k.x * k.strain);
            w[1] = e * (1 - k.y * k.y * k.strain);
            w[3] = -e * k.x * k.y * k.strain;
        }
    }
    internal::tally<Virial, kDefaultBlock>(e, w, partial, stride, offset + blockIdx.x);
}

// Split long mode sums across blocks even for a slab of only a few ions.
// Every atom in the block reuses a shared tile of weighted factors.
constexpr int width = 64;
__global__ void gather(Frame::Atoms a, int n, const Mode* modes, const Factor* sums, int count, Force* forces)
{
    struct Wave
    {
        double x, y, t, re, im;
    };
    __shared__ Wave tile[width];
    const int lane = threadIdx.x;
    const int i = blockIdx.x * width + lane;
    const double x = i < n ? a.x[i] : 0;
    const double y = i < n ? a.y[i] : 0;
    const double z = i < n ? static_cast<double>(a.z[i]) - a.z[0] : 0;
    Force f{};
    for (int base = blockIdx.y * width; base < count; base += gridDim.y * width)
    {
        if (base + lane < count)
        {
            const auto k = modes[base + lane];
            const auto s = sums[base + lane];
            tile[lane] = {k.x, k.y, k.t, k.weight * s.real, k.weight * s.imag};
        }
        __syncthreads();
        if (i < n)
        {
            for (int j = 0; j < width && base + j < count; ++j)
            {
                const auto k = tile[j];
                double s = 0;
                double c = 0;
                sincos(k.x * x + k.y * y + k.t * z, &s, &c);
                const double d = s * k.re - c * k.im;
                f.x += d * k.x;
                f.y += d * k.y;
                f.z += d * k.t;
            }
        }
        __syncthreads();
    }
    if (i < n)
        forces[static_cast<std::size_t>(blockIdx.y) * n + i] = f;
}

template <bool Virial>
__global__ void finish(Frame::Atoms a, int n, ForceFault* fault, const Force* forces, int parts, double self,
                       acc_t* partial, int stride, int offset)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    double w[6] = {};
    if (i < n)
    {
        Force f{};
        for (int j = 0; j < parts; ++j)
        {
            const auto p = forces[static_cast<std::size_t>(j) * n + i];
            f.x += p.x;
            f.y += p.y;
            f.z += p.z;
        }
        const double q = a.charge[i];
        e = self * q * q;
        add_force_owned(a.fx, i, 2 * q * f.x, fault);
        add_force_owned(a.fy, i, 2 * q * f.y, fault);
        add_force_owned(a.fz, i, 2 * q * f.z, fault);
        if constexpr (Virial)
        {
            const double moment = 2 * q * (static_cast<double>(a.z[i]) - a.z[0]);
            w[2] = moment * f.z;
            w[4] = moment * f.x;
            w[5] = moment * f.y;
        }
    }
    internal::tally<Virial, kDefaultBlock>(e, w, partial, stride, offset + blockIdx.x);
}
} // namespace

struct Ewald2D::State
{
    internal::ClusterTileEngine<tile::Coulomb, true> tiles;
    pos_t* open_z = nullptr;
    Mode* modes = nullptr;
    Factor* sums = nullptr;
    Force* forces = nullptr;
    int count = 0, zero = 0, parts = 0, n = 0;
    State() = default;
    ~State()
    {
        cudaFree(open_z);
        cudaFree(modes);
        cudaFree(sums);
        cudaFree(forces);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};

Ewald2D::Ewald2D(double alpha, double cutoff, double accuracy) : Pair(cutoff), alpha_(alpha), accuracy_(accuracy)
{
    ATV::longrange::internal::validate_split(alpha, cutoff, accuracy);
}
Ewald2D::~Ewald2D() = default;
Ewald2D::Ewald2D(Ewald2D&&) noexcept = default;
void Ewald2D::destroy(const DestroyContext& /*ctx*/) { state_.reset(); }

void Ewald2D::build(const BuildContext& ctx)
{
    const auto& box = ctx.runtime.host_box;
    const double lx = box.cell[0];
    const double ly = box.cell[4];
    const double lz = box.cell[8];
    const int n = ctx.frame.n_local();
    if (ctx.frame.row_counts)
        throw std::invalid_argument("Ewald2D: require one GPU");
    ATV::longrange::internal::validate_slab(box.ortho, n, lx, ly, lz, pair_cutoff());
    const auto& a = ctx.frame.atoms;
    std::vector<force_t> x(n);
    std::vector<force_t> y(n);
    std::vector<force_t> z(n);
    std::vector<force_t> q(n);
    const auto bytes = n * sizeof(force_t);
    ATV_CUDA_CHECK(cudaMemcpy(x.data(), a.x, bytes, cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(y.data(), a.y, bytes, cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(z.data(), a.z, bytes, cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(q.data(), a.charge, bytes, cudaMemcpyDeviceToHost));
    std::vector<ImageInt> image(3 * n);
    ATV_CUDA_CHECK(cudaMemcpy(image.data(), a.image, image.size() * sizeof(ImageInt), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        z[i] += lz * image[3 * i + 2];
    const double span = ATV::longrange::internal::occupied_span(n, x.data(), y.data(), z.data(), q.data()) + 1 / alpha_;
    const ATV::longrange::SlabQuadrature grid(lx, ly, span, alpha_, accuracy_);
    const double ke = ctx.runtime.units.coulomb_constant();
    const auto limit = std::numeric_limits<int>::max() - kDefaultBlock;
    if (grid.modes.size() > limit / grid.nodes.size())
        throw std::length_error("Ewald2D: too many reciprocal nodes");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.n = n;
    ATV_CUDA_CHECK(device_malloc(&s.open_z, n * sizeof(pos_t)));
    s.count = static_cast<int>(grid.modes.size() * grid.nodes.size());
    s.zero = static_cast<int>(grid.nodes.size());
    s.parts = std::min(256, grid_size(s.count, width));
    std::vector<Mode> modes(s.count);
    int next = s.zero;
    for (const auto& g : grid.modes)
    {
        int index = g.square == 0 ? 0 : next;
        for (const auto& node : grid.nodes)
        {
            const double inv = 1 / (g.square + node.t * node.t);
            modes[index++] = {g.x, g.y, node.t, ke * node.weight * g.gaussian * inv,
                              ATV::longrange::PlanarMode::strain_factor(inv, grid.beta)};
        }
        if (g.square != 0)
            next = index;
    }
    ATV_CUDA_CHECK(device_malloc(&s.modes, modes.size() * sizeof(Mode)));
    ATV_CUDA_CHECK(cudaMemcpy(s.modes, modes.data(), modes.size() * sizeof(Mode), cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(device_malloc(&s.sums, modes.size() * sizeof(Factor)));
    ATV_CUDA_CHECK(device_malloc(&s.forces, std::size_t(n) * s.parts * sizeof(Force)));
    const potentials::CoulKernel kernel{ke, alpha_, pair_cutoff() * pair_cutoff()};
    s.tiles.build(ctx, tile::Coulomb{kernel, a.charge}, grid_size(s.count) + grid_size(n));
}

void Ewald2D::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (has_input_change(changes, InputChange::Cell | InputChange::Charge))
        build(ctx);
}

void Ewald2D::compute(const LaunchContext& ctx)
{
    const auto& s = *state_;
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    if (frame.n_local() != s.n)
        throw std::runtime_error("Ewald2D: rebuild after changing atom count");
    auto a = frame.atoms;
    unwrap_z<<<grid_size(s.n), kDefaultBlock, 0, stream>>>(a, s.n, ctx.runtime.host_box.cell[8], s.open_z);
    a.z = s.open_z;
    const auto& tiles = s.tiles;
    const double self = ATV::longrange::self_energy_prefactor(alpha_, ctx.runtime.units.coulomb_constant());
    auto run = [&]<bool E, bool V> {
        tiles.tiles<E, V>(ctx, static_cast<force_t>(pair_cutoff() * pair_cutoff()), nullptr, s.open_z);
        structure<true><<<s.zero, 128, 0, stream>>>(a, s.n, s.modes, s.sums);
        if (s.count > s.zero)
            structure<false><<<s.count - s.zero, 128, 0, stream>>>(a, s.n, s.modes + s.zero, s.sums + s.zero);
        planar<V><<<grid_size(s.count), kDefaultBlock, 0, stream>>>(s.modes, s.sums, s.count, tiles.partial(),
                                                                    tiles.partial_stride(), tiles.extra_offset());
        gather<<<dim3(grid_size(s.n, width), s.parts), width, 0, stream>>>(a, s.n, s.modes, s.sums, s.count, s.forces);
        finish<V><<<grid_size(s.n), kDefaultBlock, 0, stream>>>(a, s.n, frame.force_fault, s.forces, s.parts, self,
                                                                tiles.partial(), tiles.partial_stride(),
                                                                tiles.extra_offset() + grid_size(s.count));
        tiles.reduce<E, V>(ctx, energy_term(frame.scalars, EnergyKind::Pair, E), V ? frame.scalars->stress : nullptr);
    };
    if (ctx.energy_requested)
    {
        if (ctx.stress_requested)
        {
            run.template operator()<true, true>();
        }
        else
        {
            run.template operator()<true, false>();
        }
    }
    else if (ctx.stress_requested)
    {
        run.template operator()<false, true>();
    }
    else
    {
        run.template operator()<false, false>();
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda
