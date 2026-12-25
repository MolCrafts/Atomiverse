#include "atomiverse/cuda/bias/harmonic_bias.cuh"

#include <algorithm>
#include <stdexcept>
#include <typeinfo>

#include "../../core/bias/geometry.h"
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::bias {
namespace internal {
struct Record {
    TagInt tags[4]{};
    int rows[4]{-1, -1, -1, -1};
    int count;
    double k, center;
    double cv = 0, energy = 0;
    enum { ok, invalid_tag, undefined_cv } error = ok;
};
} // namespace internal
namespace {
using internal::Record;

// One block owns the mapping. Only a cache miss walks the owned tag column.
// A second hit on the same slot marks the tuple ambiguous.
__device__ bool resolve(Record& rec, const std::int64_t* tags, int n) {
    const int lane = threadIdx.x;
    bool miss = false;
    if (lane < rec.count) {
        const int row = rec.rows[lane];
        miss = row < 0 || row >= n || tags[row] != rec.tags[lane];
    }
    if (!__syncthreads_or(miss))
        return true;
    __shared__ int found[4];
    if (lane < rec.count)
        found[lane] = -1;
    __syncthreads();
    bool duplicate = false;
    for (int row = lane; row < n; row += blockDim.x)
        for (int i = 0; i < rec.count; ++i)
            if (tags[row] == rec.tags[i] && atomicCAS(found + i, -1, row) != -1)
                duplicate = true;
    __syncthreads();
    if (__syncthreads_or(duplicate || (lane < rec.count && found[lane] < 0))) {
        if (lane == 0)
            rec.error = Record::invalid_tag;
        return false;
    }
    if (lane < rec.count)
        rec.rows[lane] = found[lane];
    __syncthreads();
    return true;
}

__global__ void setup(Record* out, Record initial, const std::int64_t* tags,
                      int n) {
    if (!threadIdx.x)
        *out = initial;
    __syncthreads();
    resolve(*out, tags, n);
}

template <int N>
__global__ void restrain(Record* state, Frame::Atoms a, int n, Box box_arg,
                         ForceFault* fault, bool forces, acc_t* energy,
                         acc_t* stress) {
    auto& rec = *state;
    if (rec.error != Record::ok || !resolve(rec, a.tag, n) || threadIdx.x)
        return;
    double r[N][3];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int row = rec.rows[i];
        r[i][0] = load_position(a.x, a.x_corr, row);
        r[i][1] = load_position(a.y, a.y_corr, row);
        r[i][2] = load_position(a.z, a.z_corr, row);
    }
    const auto box = box_arg.current().as<double>();
    ATV::bias::internal::Geometry g{};
    if (!ATV::bias::internal::evaluate(
            r,
            [&box](double& x, double& y, double& z) { box.min_image(x, y, z); },
            forces || stress, g)
        || !isfinite(g.value)) {
        rec.error = Record::undefined_cv;
        return;
    }
    const double d = g.value - rec.center, scale = -rec.k * d;
    rec.cv = g.value;
    rec.energy = 0.5 * rec.k * d * d;
    DeferredForceAdds<12> adds;
    if (forces) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto* grad = g.gradient[i];
            adds.add(3 * i, a.fx, rec.rows[i], scale * grad[0], fault);
            adds.add(3 * i + 1, a.fy, rec.rows[i], scale * grad[1], fault);
            adds.add(3 * i + 2, a.fz, rec.rows[i], scale * grad[2], fault);
        }
    }
    if (energy)
        atomicAdd(energy, acc_t(rec.energy));
    if (stress) {
        double v[6]{};
        g.virial(N, scale, v);
        for (int i = 0; i < 6; ++i)
            atomicAdd(stress + i, acc_t(v[i]));
    }
    adds.check(fault);
}
} // namespace

HarmonicBias::HarmonicBias(std::unique_ptr<cpu::bias::CollectiveVariable> cv,
                           double k, double center)
    : k_(k), center_(center) {
    if (!cv || !(k > 0))
        throw std::invalid_argument(
            "HarmonicBias: provide a CV and positive k");
    auto capture = [&](const auto& tags) {
        count_ = std::size(tags);
        std::copy_n(tags, count_, tags_);
    };
    using namespace cpu::bias;
    const auto& type = typeid(*cv);
    if (type == typeid(DistanceCV))
        capture(static_cast<const DistanceCV&>(*cv).tags_);
    else if (type == typeid(AngleCV))
        capture(static_cast<const AngleCV&>(*cv).tags_);
    else if (type == typeid(DihedralCV))
        capture(static_cast<const DihedralCV&>(*cv).tags_);
    else
        throw std::invalid_argument(
            "HarmonicBias: use DistanceCV, AngleCV or DihedralCV");
}

void HarmonicBias::build(const BuildContext& ctx) {
    Record initial{};
    std::copy_n(tags_, count_, initial.tags);
    initial.count = count_;
    initial.k = k_;
    initial.center = center_;
    ATV_CUDA_CHECK(device_malloc(&record_, sizeof(Record)));
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    setup<<<1, kDefaultBlock, 0, stream>>>(
        record_, initial, ctx.frame.atoms.tag, ctx.frame.n_local());
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    on_retrieve(ctx);
}

void HarmonicBias::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto submit = [&]<int N>() {
        restrain<N><<<1, kDefaultBlock, 0, stream>>>(
            record_, f.atoms, f.n_local(), ctx.runtime.host_box, f.force_fault,
            ctx.forces_requested,
            ctx.energy_requested ? &f.scalars->energy : nullptr,
            ctx.stress_requested ? &f.scalars->stress[0] : nullptr);
    };
    if (count_ == 2)
        submit.operator()<2>();
    else if (count_ == 3)
        submit.operator()<3>();
    else
        submit.operator()<4>();
    ATV_CUDA_CHECK(cudaGetLastError());
}

void HarmonicBias::on_retrieve(const BuildContext&) {
    Record host{};
    ATV_CUDA_CHECK(
        cudaMemcpy(&host, record_, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.error == Record::invalid_tag)
        throw std::runtime_error(
            "HarmonicBias: provide each selected tag exactly once locally");
    if (host.error == Record::undefined_cv)
        throw std::runtime_error("HarmonicBias: undefined CV geometry");
    last_cv_ = host.cv;
    last_u_ = host.energy;
}

void HarmonicBias::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(record_));
    record_ = nullptr;
}
} // namespace ATV::cuda::bias
