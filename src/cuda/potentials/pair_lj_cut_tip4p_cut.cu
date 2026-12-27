/// @file cuda/potentials/pair_lj_cut_tip4p_cut.cu
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/potentials/lj_kernel.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_tip4p_cut.cuh"
#include "internal/coulomb_pair.cuh"
#include <limits>
#include <unordered_map>
#include <vector>

namespace ATV::cuda {
namespace {
using Coul = internal::CoulombPair<false>;

// Frame rows remain stable while the list reorders slots. Only oxygen
// offsets change. The other rows stay zero from setup.
__global__ void refresh_sites(const int3* waters, int count, Frame::Atoms atoms,
                              Box box_arg, force_t half_alpha, force_t* offsets,
                              int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto w = waters[i];
    const auto box = box_arg.current().as<force_t>();
    force_t x1 = atoms.x[w.y] - atoms.x[w.x], y1 = atoms.y[w.y] - atoms.y[w.x],
            z1 = atoms.z[w.y] - atoms.z[w.x];
    force_t x2 = atoms.x[w.z] - atoms.x[w.x], y2 = atoms.y[w.z] - atoms.y[w.x],
            z2 = atoms.z[w.z] - atoms.z[w.x];
    box.min_image(x1, y1, z1);
    box.min_image(x2, y2, z2);
    offsets[w.x] = half_alpha * (x1 + x2);
    offsets[n + w.x] = half_alpha * (y1 + y2);
    offsets[2 * n + w.x] = half_alpha * (z1 + z2);
}

struct WaterTerm {
    Coul coul;
    tile::LJ lj;
    int* parent;
    force_t* offsets;
    fixed_t* sites;
    int n;
    bool electrostatic;
    using Param = Coul::Param;
    __device__ Param param(int i) const { return coul.param(i); }
    struct Site {
        Param atom;
        force_t x, y, z;
    };
    __device__ Site live(Param p, int i) const {
        if (i < 0)
            return {};
        if (!electrostatic)
            return {p, 0, 0, 0};
        return {p, offsets[i], offsets[n + i], offsets[2 * n + i]};
    }
    __device__ static Site shfl(Site s, int lane) {
        return {Coul::shfl(s.atom, lane), warp::shuffle_converged(s.x, lane),
                warp::shuffle_converged(s.y, lane),
                warp::shuffle_converged(s.z, lane)};
    }
    __device__ void displace(Site a, Site b, force_t& x, force_t& y,
                             force_t& z) const {
        x += b.x - a.x;
        y += b.y - a.y;
        z += b.z - a.z;
    }
    __device__ tile::Contribution pair(force_t r2, Site a, Site b) const {
        if (electrostatic) {
            if (!(r2 > 0 && r2 < force_t(coul.base.kernel.cutoff_sq)))
                return {};
            return coul.pair(r2, a.atom, b.atom);
        }
        const int i = a.atom.row, j = b.atom.row;
        if (parent[i] != i || parent[j] != j)
            return {};
        const auto scale = coul.weights.scale(i, j);
        if (scale == 0)
            return {};
        const auto c = lj.pair(r2, {}, {});
        return {scale * c.fpair, scale * c.energy};
    }
    void force_columns(fixed_t*& x, fixed_t*& y, fixed_t*& z) const {
        if (electrostatic) {
            x = sites;
            y = sites + n;
            z = sites + 2 * n;
        }
    }
};

// Each row has a single writer. A hydrogen retains its own charge force
// and takes half the redistributed fraction of its parent's site force.
__global__ void distribute(const int* parent, const fixed_t* sites, int n,
                           force_t alpha, Frame::Atoms atoms,
                           ForceFault* fault) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int o = parent[i];
    fixed_t* columns[] = {atoms.fx, atoms.fy, atoms.fz};
    for (int d = 0; d < 3; ++d) {
        auto f = decode_force<force_t>(sites[d * n + i]);
        if (o == i)
            f *= 1 - alpha;
        else if (o >= 0)
            f += force_t(.5) * alpha * decode_force<force_t>(sites[d * n + o]);
        add_force_owned(columns[d], i, f, fault);
    }
}
} // namespace

struct PairLJCutTip4pCut::State {
    internal::ClusterTileEngine<WaterTerm> tiles;
    WaterTerm term{};
    int3* waters = nullptr;
    int count = 0;
    ~State() {
        cudaFree(waters);
        cudaFree(term.parent);
        cudaFree(term.offsets);
        cudaFree(term.sites);
    }
};

PairLJCutTip4pCut::PairLJCutTip4pCut(int type_O, int type_H, double qdist,
                                     double r_oh, double theta_hoh,
                                     double epsilon_OO, double sigma_OO,
                                     double cut_lj, double cut_coul)
    : Pair(std::max(cut_lj, (cut_coul > 0 ? cut_coul : cut_lj) + 2 * qdist)),
      oxygen_(type_O), hydrogen_(type_H), qdist_(qdist), epsilon_(epsilon_OO),
      sigma_(sigma_OO), lj_(cut_lj), coul_(cut_coul > 0 ? cut_coul : cut_lj) {
    if (type_O == type_H
        || !(qdist >= 0 && r_oh > 0 && theta_hoh > 0 && theta_hoh < units::pi
             && epsilon_ >= 0 && sigma_ > 0 && lj_ > 0)
        || !std::isfinite(cutoff_) || !std::isfinite(cut_coul)
        || !std::isfinite(r_oh) || !std::isfinite(epsilon_)
        || !std::isfinite(sigma_))
        throw std::invalid_argument(
            "PairLJCutTip4pCut: expected distinct O/H types, finite TIP4P "
            "geometry and LJ parameters");
    alpha_ = qdist / (r_oh * std::cos(theta_hoh * .5));
}
PairLJCutTip4pCut::~PairLJCutTip4pCut() = default;
PairLJCutTip4pCut::PairLJCutTip4pCut(PairLJCutTip4pCut&&) noexcept = default;
PairLJCutTip4pCut&
PairLJCutTip4pCut::operator=(PairLJCutTip4pCut&&) noexcept = default;
PairLJCutTip4pCut& PairLJCutTip4pCut::set_special_bonds(double a, double b,
                                                        double c) & {
    s12_ = a;
    s13_ = b;
    s14_ = c;
    return *this;
}
PairLJCutTip4pCut PairLJCutTip4pCut::set_special_bonds(double a, double b,
                                                       double c) && {
    set_special_bonds(a, b, c);
    return std::move(*this);
}

void PairLJCutTip4pCut::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    const int n = f.n_atoms();
    if (f.n_ghost() || f.n_local() != n || f.row_counts)
        throw std::invalid_argument(
            "PairLJCutTip4pCut requires a single GPU without halo rows");
    std::vector<std::int64_t> tags(n);
    std::vector<int> types(n), parent(n, -1);
    if (n) {
        ATV_CUDA_CHECK(cudaMemcpy(tags.data(), f.atoms.tag, n * sizeof(tags[0]),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(types.data(), f.atoms.type, n * sizeof(int),
                                  cudaMemcpyDeviceToHost));
    }
    std::unordered_map<std::int64_t, int> rows;
    rows.reserve(n);
    for (int i = 0; i < n; ++i)
        if (!rows.emplace(tags[i], i).second)
            throw std::invalid_argument(
                "PairLJCutTip4pCut: assign unique atom tags");
    std::vector<int3> waters;
    for (int i = 0; i < n; ++i) {
        if (types[i] != oxygen_)
            continue;
        auto hydrogen = [&](int k) {
            if (tags[i] <= std::numeric_limits<std::int64_t>::max() - k) {
                auto it = rows.find(tags[i] + k);
                if (it != rows.end() && types[it->second] == hydrogen_)
                    return it->second;
            }
            throw std::invalid_argument(
                "PairLJCutTip4pCut: oxygen tag " + std::to_string(tags[i])
                + " requires hydrogen tags t+1 and t+2");
        };
        const int h1 = hydrogen(1), h2 = hydrogen(2);
        parent[i] = parent[h1] = parent[h2] = i;
        waters.push_back({i, h1, h2});
    }
    internal::CoulombWeights weights;
    weights.set(s12_, s13_, s14_);
    auto s = std::make_unique<State>();
    auto& term = s->term;
    term.n = n;
    term.coul = Coul(
        f, {ctx.runtime.units.coulomb_constant(), 0, coul_ * coul_}, weights);
    term.lj = {{epsilon_, sigma_ * sigma_, lj_ * lj_,
                kernels::lj_shift(epsilon_, sigma_, lj_)}};
    if (n) {
        ATV_CUDA_CHECK(device_malloc(&term.parent, n * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemcpy(term.parent, parent.data(), n * sizeof(int),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(
            device_malloc(&term.offsets, 3ull * n * sizeof(force_t)));
        ATV_CUDA_CHECK(cudaMemset(term.offsets, 0, 3ull * n * sizeof(force_t)));
        ATV_CUDA_CHECK(device_malloc(&term.sites, 3ull * n * sizeof(fixed_t)));
    }
    s->count = static_cast<int>(waters.size());
    if (s->count) {
        ATV_CUDA_CHECK(device_malloc(&s->waters, waters.size() * sizeof(int3)));
        ATV_CUDA_CHECK(cudaMemcpy(s->waters, waters.data(),
                                  waters.size() * sizeof(int3),
                                  cudaMemcpyHostToDevice));
    }
    s->tiles.build(ctx, term, 0);
    state_ = std::move(s);
}
void PairLJCutTip4pCut::destroy(const DestroyContext&) { state_.reset(); }
void PairLJCutTip4pCut::invalidate_inputs(InputChange changes,
                                          const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}
void PairLJCutTip4pCut::compute(const LaunchContext& ctx) {
    auto& s = *state_;
    auto term = s.term;
    const int n = term.n;
    if (!n)
        return;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    if (s.count) {
        refresh_sites<<<grid_size(s.count), kDefaultBlock, 0, stream>>>(
            s.waters, s.count, ctx.frame.atoms, ctx.runtime.host_box,
            force_t(.5 * alpha_), term.offsets, n);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    ATV_CUDA_CHECK(
        cudaMemsetAsync(term.sites, 0, 3ull * n * sizeof(fixed_t), stream));
    if (epsilon_ > 0)
        s.tiles.compute(ctx, force_t(lj_ * lj_));
    term.electrostatic = true;
    const double reach = coul_ + 2 * qdist_;
    s.tiles.compute(ctx, force_t(reach * reach), &term);
    distribute<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        term.parent, term.sites, n, force_t(alpha_), ctx.frame.atoms,
        ctx.frame.force_fault);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda
