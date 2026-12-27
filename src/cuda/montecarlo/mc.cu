#include "atomiverse/cuda/montecarlo/mc.cuh"

#include "atomiverse/core/driver_template_impl.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/montecarlo/internal/mc.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/lj_kernel.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

template class ATV::Driver<ATV::sampling::Phase, ATV::cuda::device_tag>;

namespace ATV::cuda::mc {
namespace {
using internal::Transaction;
using internal::Trial;
using sampling::Phase;

__global__ void bootstrap(Transaction* tx, std::uint64_t seed, bool initialize,
                          const Trial* replay) {
    if (initialize)
        curand_init(seed, 0, 0, &tx->rng);
    tx->accepts = 0;
    tx->commit = true;
    tx->replay = replay;
}

// Exactly [0,1), including zero and excluding one, also for strict u < p.
__device__ double uniform(Transaction* tx) {
    const auto high = static_cast<unsigned long long>(curand(&tx->rng)) << 21;
    return double(high | (curand(&tx->rng) >> 11)) * 0x1p-53;
}

__global__ void propose(Transaction* tx, Frame::Atoms a, Box box, unsigned n,
                        double delta) {
    tx->candidate = 0;
    auto& t = tx->move;
    if (tx->replay) {
        t = *tx->replay++;
    } else {
        // Discard the incomplete residue cycle of the 32-bit range.
        unsigned word;
        do {
            word = curand(&tx->rng);
        } while (word < (-n) % n);
        t.row = word % n;
        for (double& d : t.displacement)
            d = delta * (2 * uniform(tx) - 1);
    }
    const int i = t.row;
    if (i < 0)
        return;
    pos_t* p[]{a.x, a.y, a.z};
    pos_t* c[]{a.x_corr, a.y_corr, a.z_corr};
    mixed_t r[3];
    auto* image = a.image + 3 * i;
    for (int k = 0; k < 3; ++k) {
        tx->image[k] = image[k];
        tx->position[k] = p[k][i];
        if constexpr (kPositionCorrection)
            tx->correction[k] = c[k][i];
        r[k] = load_position(p[k], c[k], i) + mixed_t(t.displacement[k]);
    }
    box.wrap_position(r[0], r[1], r[2], image);
    for (int k = 0; k < 3; ++k)
        store_position(p[k], c[k], i, r[k]);
}

// A trial can cross the skin. Visit every live cluster slot once so both
// neighborhoods are covered even if the proposal triggered a rebuild.
__global__ void translation_delta(Transaction* tx, Frame::Atoms a, Box box_arg,
                                  const int* rows, const pos_t* x,
                                  const pos_t* y, const pos_t* z, int slots,
                                  tile::LJ term, ForceFault* fault) {
    const int i = tx->move.row;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = slot < slots ? rows[slot] : -1;
    double delta = 0;
    if (i >= 0 && j >= 0 && j != i) {
        const auto box = box_arg.current().as<force_t>();
        auto energy = [&](force_t dx, force_t dy, force_t dz) -> double {
            box.min_image(dx, dy, dz);
            const force_t r2 = dx * dx + dy * dy + dz * dz;
            if (!(r2 > 0 && r2 < force_t(term.kernel.cutoff())))
                return 0;
            const auto pair = term.pair(r2, {}, {});
            // A rejected proposal must not hide a force conversion fault.
            fixed_t word;
            if (!encode_force(pair.fpair * dx, word)
                || !encode_force(pair.fpair * dy, word)
                || !encode_force(pair.fpair * dz, word))
                raise_force_fault(fault, ForceFault::kConversion, i);
            return pair.energy;
        };
        delta = energy(x[slot] - a.x[i], y[slot] - a.y[i], z[slot] - a.z[i])
                - energy(x[slot] - tx->position[0], y[slot] - tx->position[1],
                         z[slot] - tx->position[2]);
    }
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    const double sum = Reduce(tmp).Sum(delta);
    if (threadIdx.x == 0 && sum != 0)
        atomicAdd(&tx->candidate, sum);
}

__device__ void rollback(Transaction* tx, Frame::Atoms a) {
    const int row = tx->move.row;
    if (row < 0)
        return;
    pos_t* p[]{a.x, a.y, a.z};
    pos_t* c[]{a.x_corr, a.y_corr, a.z_corr};
    for (int k = 0; k < 3; ++k) {
        p[k][row] = tx->position[k];
        if constexpr (kPositionCorrection)
            c[k][row] = tx->correction[k];
        a.image[3 * row + k] = tx->image[k];
    }
}

__global__ void metropolis(Transaction* tx, const SystemScalars* trial,
                           double kt, Frame::Atoms a) {
    // Only the last candidate is published. Intermediate translations
    // without readers need just the energy difference and geometry.
    if (trial)
        tx->candidate = trial->energy;
    const double de =
        trial ? trial->energy - tx->accepted.energy : tx->candidate;
    tx->commit =
        tx->move.row >= 0
        && (de <= 0
            || (tx->replay ? tx->move.uniform : uniform(tx)) < exp(-de / kt));
    tx->accepts += tx->commit;
    if (!trial && !tx->commit) {
        rollback(tx, a);
        // The geometry is now accepted. The next full score must save
        // this state even when the last local proposal was rejected.
        tx->commit = true;
    }
}

} // namespace

// Each lane owns one raw force triple. The force fault is deliberately
// outside both snapshots, so a rejected trial cannot hide an overflow.
__global__ void internal::resolve(Transaction* tx, Frame::Atoms a,
                                  SystemScalars* scalars, fixed_t* saved,
                                  int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    fixed_t* forces[]{a.fx, a.fy, a.fz};
    for (int k = 0; k < 3; ++k) {
        auto& word = saved[std::size_t(k) * n + i];
        if (tx->commit)
            word = forces[k][i];
        else
            forces[k][i] = word;
    }
    if (i != 0)
        return;
    if (tx->commit) {
        tx->accepted = *scalars;
        return;
    }
    *scalars = tx->accepted;
    rollback(tx, a);
}

TranslateMove::TranslateMove(double delta) : delta_(delta) {
    if (!(delta > 0 && std::isfinite(delta)))
        throw std::invalid_argument(
            "TranslateMove requires a positive finite half-width");
}

void TranslateMove::launch(const LaunchContext& ctx) {
    if (!transaction_)
        throw std::logic_error("TranslateMove requires cuda::mc::MC");
    propose<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        transaction_, ctx.frame.atoms, ctx.runtime.host_box,
        ctx.frame.n_atoms(), delta_);
}

MC::MC(double temperature, std::uint64_t seed)
    : temperature_(temperature), seed_(seed) {
    if (!(temperature > 0 && std::isfinite(temperature)))
        throw std::invalid_argument(
            "MC requires a positive finite temperature");
    on(Phase::energy).add(ZeroForces{}, -1000);
    on(Phase::energy).add(ZeroEnergy{}, -999);
    on(Phase::energy).add(ZeroStress{}, -998);
}

MC::~MC() {
    if (transaction_)
        cudaFree(transaction_);
}

void MC::validate_components() const {
    int moves = 0, forces = 0, energy = 0, stress = 0;
    NeighborList* list = nullptr;
    const NeighborConsumer* pair = nullptr;
    for (const auto& b : mounted()) {
        auto* c = b.component;
        if (b.phase == slot_of(Phase::end_of_step)
            && has_role(c->role(), RoleFlag::FrameImmutable)
            && loop_required(c->role()))
            continue;
        if (c->frequency() > 1)
            throw std::invalid_argument("MC must score every trial");
        if (b.phase == slot_of(Phase::propose)
            && dynamic_cast<TranslateMove*>(c)) {
            ++moves;
            continue;
        }
        if (b.phase != slot_of(Phase::energy))
            throw std::invalid_argument(
                "MC requires translation and synchronous read-only observers");
        if (auto* provider = dynamic_cast<NeighborList*>(c);
            provider && !list && b.order == -10) {
            list = provider;
        } else if (typeid(*c) == typeid(PairLJCut) && !pair && b.order == 0) {
            pair = c->as_neighbor_consumer();
        } else if (b.order < 0 && typeid(*c) == typeid(ZeroForces)) {
            ++forces;
        } else if (b.order < 0 && typeid(*c) == typeid(ZeroEnergy)) {
            ++energy;
        } else if (b.order < 0 && typeid(*c) == typeid(ZeroStress)) {
            ++stress;
        } else
            throw std::invalid_argument(
                "MC supports stateless PairLJCut scoring only");
    }
    if (forces != 1 || energy != 1 || stress != 1)
        throw std::invalid_argument(
            "MC needs one force, energy and stress clear before scoring");
    if (moves != 1 || !list || !pair || has_criterion())
        throw std::invalid_argument("MC needs one TranslateMove, NeighborList "
                                    "and PairLJCut with a fixed budget");
    const double required = pair->neighbor_cutoff();
    if (!std::isfinite(list->cutoff()) || !std::isfinite(required)
        || required < 0 || list->cutoff() < required)
        throw std::invalid_argument(
            "MC NeighborList cutoff must cover PairLJCut without the skin");
    list->set_rebuild_on_request(false);
}

BigInt MC::run(cpu::Frame& frame, BigInt budget) {
    require_mutable_();
    if (plan().kind != PhaseKind::Sampling)
        throw std::logic_error("Build MC before running it");
    validate_components();
    const int n = frame.nlocal();
    if (budget < 0 || budget > std::numeric_limits<BigInt>::max() - attempts_
        || n <= 0 || frame.nghost())
        throw std::invalid_argument("MC needs a nonnegative budget and a "
                                    "nonempty local frame without ghosts");
    constexpr int energy = slot_of(Phase::energy),
                  end = slot_of(Phase::end_of_step);
    auto& move = dynamic_cast<TranslateMove&>(
        *plan().slots[slot_of(Phase::propose)].ops.front().component);
    auto replay = move.trials();
    if (!replay.empty() && replay.size() != std::size_t(budget))
        throw std::invalid_argument("Supply one replay proposal per trial");
    for (const auto& t : replay)
        if (t.row < -1 || t.row >= n || !(t.uniform >= 0 && t.uniform < 1)
            || !std::isfinite(t.displacement[0])
            || !std::isfinite(t.displacement[1])
            || !std::isfinite(t.displacement[2]))
            throw std::invalid_argument("Invalid replay row or uniform");
    DispatchGuard dispatch{*this};
    struct RunCleanup {
        MC& chain;
        TranslateMove& move;
        ~RunCleanup() {
            move.transaction_ = nullptr;
            if (chain.backend_)
                chain.backend_->set_report_step(-1);
        }
    } cleanup{*this, move};
    try {
        setup_pass(frame);
        auto& ctx = backend_->context();
        auto& f = backend_->frame();
        const double kt = ctx.units.thermal_energy(temperature_);
        auto stream = static_cast<cudaStream_t>(ctx.stream);
        thrust::device_vector<fixed_t> forces(3 * std::size_t(n));
        thrust::device_vector<Trial> trials(replay.begin(), replay.end());
        const bool initialize = !transaction_;
        if (initialize)
            ATV_CUDA_CHECK(device_malloc(&transaction_, sizeof(Transaction)));
        move.transaction_ = transaction_;
        bootstrap<<<1, 1, 0, stream>>>(
            transaction_, seed_, initialize,
            replay.empty() ? nullptr : thrust::raw_pointer_cast(trials.data()));
        auto snapshot = [&] {
            internal::resolve<<<grid_size(n), kDefaultBlock, 0, stream>>>(
                transaction_, f.atoms, f.scalars,
                thrust::raw_pointer_cast(forces.data()), n);
        };
        backend_->execute_phases(attempts_, energy, end);
        snapshot();
        NeighborList* list = nullptr;
        const PairLJCut* pair = nullptr;
        for (const auto& op : plan().slots[energy].ops)
            if (auto* provider = dynamic_cast<NeighborList*>(op.component))
                list = provider;
            else if (auto* lj = dynamic_cast<PairLJCut*>(op.component))
                pair = lj;
        const bool observe = !plan().slots[end].ops.empty();
        if (budget > 0)
            backend_->set_report_step(attempts_ + budget - 1);
        BigInt i = 0;
        if (!observe && !pair->table_ && !pair->has_exclusions_ && budget > 1) {
            const double rc = pair->cutoff();
            const double shift =
                pair->energy_shift_
                    ? kernels::lj_shift(pair->epsilon(), pair->sigma(), rc)
                    : 0;
            const tile::LJ term{{pair->epsilon(), pair->sigma() * pair->sigma(),
                                 rc * rc, shift}};
            for (; i < budget - 1; ++i) {
                const BigInt step = attempts_ + i;
                backend_->execute_phases(step, 0, energy);
                list->launch({ctx, f, energy, step});
                const auto& p = *ctx.md.pair_list;
                const int slots = p.num_clusters * kOpenmmClusterSize;
                translation_delta<<<grid_size(slots), kDefaultBlock, 0,
                                    stream>>>(
                    transaction_, f.atoms, ctx.host_box, p.cl_orig_index,
                    p.cl_x, p.cl_y, p.cl_z, slots, term, f.force_fault);
                metropolis<<<1, 1, 0, stream>>>(transaction_, nullptr, kt,
                                                f.atoms);
            }
            // Re-anchor the accepted mechanical state before scoring the
            // published final trial, including an exact rollback snapshot.
            backend_->execute_phases(attempts_ + i, energy, end);
            snapshot();
        }
        for (; i < budget; ++i) {
            const BigInt step = attempts_ + i;
            backend_->execute_phases(step, 0, end);
            metropolis<<<1, 1, 0, stream>>>(transaction_, f.scalars, kt,
                                            f.atoms);
            snapshot();
            if (observe) {
                // A rejected trial may itself have rebuilt the CSR. Refresh
                // from its true reference before exposing the resolved Frame.
                list->launch({ctx, f, energy, step});
                backend_->execute_phases(step, end, end + 1);
            }
        }
        ATV_CUDA_CHECK(cudaGetLastError());
        teardown_pass(frame);
        BigInt accepts;
        ATV_CUDA_CHECK(cudaMemcpy(&accepts, &transaction_->accepts,
                                  sizeof(accepts), cudaMemcpyDeviceToHost));
        if (budget) {
            double score;
            ATV_CUDA_CHECK(cudaMemcpy(&score, &transaction_->candidate,
                                      sizeof(score), cudaMemcpyDeviceToHost));
            candidate_ = score;
        }
        attempts_ += budget;
        accepts_ += accepts;
        energy_ = frame.meta.get(kEnergy);
        return budget;
    } catch (...) {
        built_plugins_.clear();
        if (backend_) {
            try {
                backend_->shutdown();
            } catch (...) {
            }
        }
        throw;
    }
}
} // namespace ATV::cuda::mc
