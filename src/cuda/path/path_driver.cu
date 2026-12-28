#include "atomiverse/cuda/path/path_driver.cuh"

#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <limits>

#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"

namespace ATV::cuda
{
namespace
{
using path::Phase;
using Selection = cub::KeyValuePair<int, double>;

struct Progress
{
    long long completed = 0;
    int satisfied = 0;
    Selection selected;
    std::int64_t step = 0;
};

/// Position and energy of an image.
struct Candidate
{
    const SystemScalars* scalars;
    __host__ __device__ Selection operator()(int i) const { return {i, scalars[i].energy}; }
};

// Only slab bases are owned. The backend retains its descriptor and sticky
// force fault, including while an image is temporarily bound for capture.
struct Storage
{
    std::vector<void*> allocations;
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    template <class T>
    T* allocate(size_t count)
    {
        T* p{};
        allocations.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&p, count * sizeof(T)));
        allocations.back() = p;
        return p;
    }
    Storage() = default;
    ~Storage()
    {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        for (auto* p : allocations)
            cudaFree(p);
    }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
};

__global__ void initialize(ReplicaBand band, Frame initial, std::int64_t step, double* linear_params)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= band.size)
        return;
    if (linear_params)
        linear_params[j] = static_cast<double>(j) / (band.size - 1);
    band.steps[j] = step;
    band.converged[j] = 0;
    auto& f = band.frames[j];
    *f.scalars = *initial.scalars;
    for (int d = 0; d < 9; ++d)
        f.box[d] = initial.box[d];
}

__global__ void expand(ReplicaBand band, Frame initial, const StorageReal* end, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= n)
        return;
    auto& a = initial.atoms;
    auto& b = band.frames[j].atoms;
    auto coordinate = [&](pos_t* value, pos_t* corr, int axis) {
        auto v = load_position(value, corr, i);
        if (!end || j == 0)
            return v;
        auto last = end[static_cast<size_t>(axis) * n + i];
        if (j == band.size - 1)
            return static_cast<mixed_t>(last);
        double t = band.parameters[j];
        return static_cast<mixed_t>((1 - t) * v + t * last);
    };
    store_position(b.x, b.x_corr, i, coordinate(a.x, a.x_corr, 0));
    store_position(b.y, b.y_corr, i, coordinate(a.y, a.y_corr, 1));
    store_position(b.z, b.z_corr, i, coordinate(a.z, a.z_corr, 2));
    b.vx[i] = a.vx[i];
    b.vy[i] = a.vy[i];
    b.vz[i] = a.vz[i];
    for (int d = 0; d < 3; ++d)
        b.image[3 * i + d] = a.image[3 * i + d];
}

__global__ void all_replicas_converged(Progress* p, int count, int budget, cudaGraphConditionalHandle handle)
{
    ++p->completed;
    cudaGraphSetConditional(handle, static_cast<unsigned int>(p->satisfied != count && p->completed < budget));
}

__global__ void gather(ReplicaBand band, Progress* p, Frame out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int j = p->selected.key;
    auto& f = band.frames[j];
    if (i == 0)
    {
        *out.scalars = *f.scalars;
        p->step = band.steps[j];
    }
    auto& a = f.atoms;
    auto& b = out.atoms;
    b.x[i] = a.x[i];
    b.y[i] = a.y[i];
    b.z[i] = a.z[i];
    if constexpr (kPositionCorrection)
    {
        b.x_corr[i] = a.x_corr[i];
        b.y_corr[i] = a.y_corr[i];
        b.z_corr[i] = a.z_corr[i];
    }
}

/// Selection of the largest energy of `count` images; the first one on ties.
/// A null scratch only asks for its size.
void select_highest(void* scratch, size_t& bytes, const SystemScalars* scalars, Selection* selected, int count,
                    cudaStream_t stream)
{
    // cub::DeviceReduce::ArgMax writes the value and the index to two outputs
    // in CUB and to one pair in the HIP library. A reduction of pairs with
    // the ArgMax operator is the same call in both.
    const auto items = thrust::make_transform_iterator(thrust::counting_iterator<int>(0), Candidate{scalars});
    ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(scratch, bytes, items, selected, count, cub::ArgMax{},
                                             Selection(0, std::numeric_limits<double>::lowest()), stream));
}
} // namespace

PathDriver::PathDriver() { on(Phase::force).add(ZeroForces{}, -1000).add(ZeroEnergy{}, -999).add(ZeroStress{}, -998); }

void PathDriver::validate_components() const
{
    if (has_criterion())
        throw std::invalid_argument("PathDriver cannot replay host criteria");
    require_force();
    require_optimizer();
    for (const auto& binding : pending_)
    {
        auto& c = *binding.component;
        bool supported = binding.phase == slot_of(Phase::force)
                             ? (typeid(c) == typeid(BondHarmonic) || typeid(c) == typeid(ZeroForces) ||
                                typeid(c) == typeid(ZeroEnergy) || typeid(c) == typeid(ZeroStress))
                             : dynamic_cast<const BandOperation*>(&c) != nullptr;
        if (!supported || !c.graph_capturable() || c.frequency() > 1 || c.frequency_phase() != 0 ||
            c.scheduling() != Scheduling::blocking || c.changes_box(binding.phase))
        {
            // NOLINTNEXTLINE(clang-analyzer-core.CallAndMessage): c is a reference, only the cast above may give null.
            throw std::invalid_argument("Unsupported CUDA path component: " + c.name());
        }
    }
}

int PathDriver::run(cpu::Frame& frame, const cpu::ReplicaExpansion& expansion, int max_iter)
{
    if (plan_.slots.empty())
        throw std::logic_error("Call PathDriver::build before run");
    const auto* linear = typeid(expansion) == typeid(cpu::LinearInterpolation)
                             ? &dynamic_cast<const cpu::LinearInterpolation&>(expansion)
                             : nullptr;
    if (!linear && typeid(expansion) != typeid(cpu::IdentityReplication))
        throw std::invalid_argument("Unsupported CUDA replica expansion");
    const int n = frame.nlocal();
    const int m = expansion.n_replicas();
    if (m < 2 || m > 65535 || n <= 0 || (linear && linear->final_.nlocal() != n))
    {
        throw std::invalid_argument("PathDriver needs matching nonempty endpoints and 2..65535 linear "
                                    "or identity images");
    }
    status_.reset();
    if (max_iter <= 0)
        return 0;
    cpu::Frame staging(frame);
    Storage storage;
    Progress result{};
    ReplicaBand band{};
    try
    {
        setup_pass(staging);
        auto& runtime = backend_->context();
        auto* stream = static_cast<cudaStream_t>(runtime.stream);
        auto& active = backend_->frame();
        const Frame owner = active;
        size_t stride = owner.capacity();
        size_t rows = stride * m;
        auto* xyz = storage.allocate<pos_t>(3 * rows);
        auto* corr = kPositionCorrection ? storage.allocate<pos_t>(3 * rows) : nullptr;
        auto* velocity = storage.allocate<mixed_t>(3 * rows);
        auto* force = storage.allocate<fixed_t>(3 * rows);
        auto* image = storage.allocate<ImageInt>(3 * rows);
        auto* cells = storage.allocate<geom_t>(9 * m);
        auto* scalars = storage.allocate<SystemScalars>(m);
        auto* params = storage.allocate<double>(m);
        band = {storage.allocate<Frame>(m), params, storage.allocate<std::int64_t>(m), storage.allocate<int>(m), m};
        std::vector<Frame> views(m, owner);
        for (int j = 0; j < m; ++j)
        {
            auto& f = views[j];
            auto& a = f.atoms;
            size_t offset = 3 * j * stride;
            a.x = xyz + offset;
            a.y = a.x + stride;
            a.z = a.y + stride;
            if constexpr (kPositionCorrection)
            {
                a.x_corr = corr + offset;
                a.y_corr = a.x_corr + stride;
                a.z_corr = a.y_corr + stride;
            }
            a.vx = velocity + offset;
            a.vy = a.vx + stride;
            a.vz = a.vy + stride;
            a.fx = force + offset;
            a.fy = a.fx + stride;
            a.fz = a.fy + stride;
            a.image = image + offset;
            f.box = cells + 9 * j;
            f.scalars = scalars + j;
        }
        ATV_CUDA_CHECK(cudaMemcpy(band.frames, views.data(), sizeof(Frame) * m, cudaMemcpyHostToDevice));
        StorageReal* end = nullptr;
        if (linear)
        {
            end = storage.allocate<StorageReal>(3 * static_cast<size_t>(n));
            size_t axis = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                const StorageReal* source = linear->final_.span(key);
                ATV_CUDA_CHECK(cudaMemcpy(end + axis * n, source, n * sizeof(StorageReal), cudaMemcpyHostToDevice));
                ++axis;
            }
        }
        else
        {
            const auto& identity = dynamic_cast<const cpu::IdentityReplication&>(expansion);
            ATV_CUDA_CHECK(cudaMemcpy(params, identity.parameters_.data(), m * sizeof(double), cudaMemcpyHostToDevice));
        }
        auto* p = storage.allocate<Progress>(1);
        size_t sum_bytes = 0;
        size_t max_bytes = 0;
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, sum_bytes, band.converged, &p->satisfied, m, stream));
        if (linear)
            select_highest(nullptr, max_bytes, scalars, &p->selected, m, stream);
        auto* scratch = storage.allocate<char>(std::max(sum_bytes, max_bytes));
        runtime.replicas = &band;
        runtime.device_step = &p->completed;

        ATV_CUDA_CHECK(cudaGraphCreate(&storage.graph, 0));
        cudaGraphConditionalHandle handle = 0;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, storage.graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams node{};
        node.type = cudaGraphNodeTypeConditional;
        node.conditional.type = cudaGraphCondTypeWhile;
        node.conditional.handle = handle;
        node.conditional.size = 1;
        cudaGraphNode_t loop = nullptr;
        ATV_CUDA_CHECK(cudaGraphAddNode(&loop, storage.graph, nullptr, nullptr, 0, &node));
        cudaGraph_t captured{};
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, node.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal));
        try
        {
            for (auto& f : views)
            {
                active = f;
                backend_->execute_phases(0, slot_of(Phase::force), slot_of(Phase::couple));
            }
            active = owner;
            ATV_CUDA_CHECK(cudaMemsetAsync(band.converged, 0, m * sizeof(int), stream));
            backend_->execute_phases(0, slot_of(Phase::couple), slot_of(Phase::COUNT));
            ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch, sum_bytes, band.converged, &p->satisfied, m, stream));
            all_replicas_converged<<<1, 1, 0, stream>>>(p, m, max_iter, handle);
        }
        catch (...)
        {
            active = owner;
            cudaStreamEndCapture(stream, &captured);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&storage.exec, storage.graph, 0));
        int tiles = (n - 1) / 256 + 1;
        ATV_CUDA_CHECK(cudaMemsetAsync(p, 0, sizeof(Progress), stream));
        initialize<<<(m + 255) / 256, 256, 0, stream>>>(band, owner, frame.meta.get(kStep), linear ? params : nullptr);
        expand<<<dim3(tiles, m), 256, 0, stream>>>(band, owner, end, n);
        ATV_CUDA_CHECK(cudaGraphLaunch(storage.exec, stream));
        if (linear)
            select_highest(scratch, max_bytes, scalars, &p->selected, m, stream);
        gather<<<tiles, 256, 0, stream>>>(band, p, owner, n);
        ATV_CUDA_CHECK(cudaGetLastError());
        teardown_pass(staging, false);
        ATV_CUDA_CHECK(cudaMemcpy(&result, p, sizeof(result), cudaMemcpyDeviceToHost));
    }
    catch (...)
    {
        if (backend_ && backend_->context().stream)
        {
            try
            {
                backend_->shutdown();
            }
            catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
            {
                // Preserve the original capture, execution or retrieval error.
            }
        }
        built_plugins_.clear();
        throw;
    }
    staging.meta.get(kStep) = result.step;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const StorageReal* src = staging.span(key);
        StorageReal* dst = frame.span(key);
        std::copy_n(src, n, dst);
    }
    frame.meta.copy_serializable_from(staging.meta);
    metrics_.replicas_converged = static_cast<double>(result.satisfied) / m;
    status_.converged = result.satisfied == m;
    if (status_.converged)
        status_.reason = "all_replicas_converged";
    return static_cast<int>(result.completed);
}
} // namespace ATV::cuda
