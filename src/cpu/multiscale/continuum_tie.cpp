#include "atomiverse/cpu/multiscale/continuum_tie.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#include <utility>
#endif

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu {

namespace {

/// Axes of the entries of `kStress`: xx yy zz xy xz yz.
constexpr int kVoigt[6][2]{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};

/// Whether a point is near enough to an element to be worth locating. The
/// margin allows for edges that bulge past their nodes.
bool near(std::span<const Vec3> position, const Vec3& point) {
    constexpr double kMargin = 0.25;
    Vec3 low = position[0], high = position[0];
    for (const Vec3& at : position)
        for (int d = 0; d < 3; ++d) {
            low[d] = std::min(low[d], at[d]);
            high[d] = std::max(high[d], at[d]);
        }
    const double margin = kMargin * (high - low).norm();
    for (int d = 0; d < 3; ++d)
        if (point[d] < low[d] - margin || point[d] > high[d] + margin)
            return false;
    return true;
}

/// Combine the values of all ranks in place; nothing to do on one rank.
template <typename T>
void over_ranks(const Context& runtime, std::span<T> values, bool sum) {
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(runtime))
        MPI_Allreduce(MPI_IN_PLACE, values.data(),
                      static_cast<int>(values.size()),
                      std::is_same_v<T, double> ? MPI_DOUBLE : MPI_INT,
                      sum ? MPI_SUM : MPI_MAX, runtime.md.dd->cart_comm);
#else
    (void)runtime, (void)values, (void)sum;
#endif
}

[[noreturn]] void reject(int tie, const std::string& reason) {
    throw std::invalid_argument("ContinuumTie: tie " + std::to_string(tie) + " "
                                + reason);
}

} // namespace

void add_ties(Frame& frame, const fem::Element& element,
              std::span<const TagInt> atom, std::span<const Vec3> point) {
    if (atom.size() != point.size())
        throw std::invalid_argument("add_ties: give one point per atom");
    if (frame.blocks.contains("ties"))
        throw std::invalid_argument("add_ties: the frame already has ties");
    const int size = static_cast<int>(element.nodes().size());
    Block ties(static_cast<int>(atom.size()));
    ties.insert(kTieAtom.key, {.dtype = ColDType::Tag});
    ties.insert(kTieNodes.key, {.dtype = ColDType::Int, .cols = size});
    ties.insert(kTieWeights.key, {.dtype = ColDType::Acc, .cols = size});
    frame.blocks.emplace("ties", std::move(ties));
    const auto nodes = frame.span(kTieNodes);
    const auto weights = frame.span(kTieWeights);
    std::vector<bool> found(atom.size(), false);
    std::vector<double> value(size);
    fem::for_each_element(
        frame, element,
        [&](int, std::span<const int> node, std::span<const Vec3> position) {
            for (std::size_t t = 0; t < atom.size(); ++t) {
                if (found[t] || !near(position, point[t]))
                    continue;
                const auto at = fem::locate(element, position, point[t]);
                if (!at)
                    continue;
                element.values(*at, value);
                for (int a = 0; a < size; ++a) {
                    nodes(t, a) = node[a];
                    weights(t, a) = value[a];
                }
                found[t] = true;
            }
        });
    std::ranges::copy(atom, frame.span(kTieAtom).data());
    const auto missing = std::ranges::find(found, false);
    if (missing != found.end()) {
        frame.blocks.erase("ties");
        throw std::invalid_argument(
            "add_ties: point " + std::to_string(missing - found.begin())
            + " lies outside the mesh; move it onto the solid");
    }
}

ContinuumTie::ContinuumTie(double stiffness) : stiffness_(stiffness) {
    if (!(stiffness > 0) || !std::isfinite(stiffness))
        throw std::invalid_argument("ContinuumTie needs a positive stiffness");
}

std::vector<DefaultBinding> ContinuumTie::default_bindings() const {
    return {ATV::make_binding(ATV::md::Phase::force)};
}

void ContinuumTie::build(const BuildContext& ctx) {
    constexpr double kWeightSlack = 1e-9; // for weights read from text
    const Frame& frame = ctx.frame;
    axis_.clear();
    for (int d = 0; d < 3; ++d)
        if (frame.has("nodes", fem::Elasticity::kUnknowns[d].value.key)) {
            axis_.push_back(d);
            // Resolved here so that a missing column fails before a step.
            (void)frame.span(kNodeTieForce[d]);
        }
    const auto atom = frame.span(kTieAtom);
    const auto node = frame.span(kTieNodes);
    const auto weight = frame.span(kTieWeights);
    const int ties = frame.block("ties").rows();
    const int nodes = frame.block("nodes").rows();
    if (ties == 0)
        throw std::invalid_argument(
            "ContinuumTie: the block 'ties' is empty; add a row per tied atom");
    if (node.cols() != weight.cols())
        throw std::invalid_argument(
            "ContinuumTie: 'nodes' and 'weights' of the ties differ in width");
    const TagInt* tag = std::as_const(frame).span(kAtom_tag).data();
    const std::unordered_set<TagInt> owned(tag, tag + frame.nlocal());
    std::vector<int> exists(ties);
    for (int t = 0; t < ties; ++t)
        exists[t] = owned.contains(atom[t]);
    over_ranks(ctx.runtime, std::span(exists), /*sum=*/false);
    for (int t = 0; t < ties; ++t) {
        if (!exists[t])
            reject(t, "names atom " + std::to_string(atom[t])
                          + ", which does not exist");
        double sum = 0;
        for (int a = 0; a < node.cols(); ++a) {
            if (node(t, a) < 0 || node(t, a) >= nodes)
                reject(t, "names node " + std::to_string(node(t, a))
                              + ", which does not exist");
            sum += weight(t, a);
        }
        if (!(std::abs(sum - 1) <= kWeightSlack))
            reject(t, "has weights that add up to " + std::to_string(sum)
                          + " instead of 1");
    }
    wire_.assign(axis_.size() * nodes + 2, 0.0);
}

void ContinuumTie::launch(const LaunchContext& ctx) {
    if (!ctx.at(ATV::md::Phase::force))
        return;
    Frame& frame = ctx.frame;
    const std::array<const StorageReal*, 3> x{frame.span(kAtom_x).data(),
                                              frame.span(kAtom_y).data(),
                                              frame.span(kAtom_z).data()};
    const std::array<AccReal*, 3> f{frame.span(kAtom_fx).data(),
                                    frame.span(kAtom_fy).data(),
                                    frame.span(kAtom_fz).data()};
    std::array<const AccReal*, 3> node_x{}, node_u{};
    std::array<AccReal*, 3> node_f{};
    for (int d = 0; d < 3; ++d)
        node_x[d] = frame.span(fem::kNodePosition[d]).data();
    for (const int d : axis_) {
        node_u[d] = frame.span(fem::Elasticity::kUnknowns[d].value).data();
        node_f[d] = frame.span(kNodeTieForce[d]).data();
        std::fill_n(node_f[d], frame.block("nodes").rows(), 0.0);
    }
    const auto atom = frame.span(kTieAtom);
    const auto nodes = frame.span(kTieNodes);
    const auto weights = frame.span(kTieWeights);
    const auto& row_of = frame.meta.get(kTagIndex); // owned atoms
    const int ties = frame.block("ties").rows();
    double energy = 0;
    int evaluated = 0;
    std::array<double, 6> virial{};
    for (int t = 0; t < ties; ++t) {
        const auto found = row_of.find(atom[t]);
        if (found == row_of.end())
            continue; // another rank owns this atom
        const int row = found->second;
        ++evaluated;
        Vec3 point;
        for (int a = 0; a < nodes.cols(); ++a) {
            const int n = nodes(t, a);
            const double w = weights(t, a);
            for (int d = 0; d < 3; ++d)
                point[d] += w * node_x[d][n];
            for (const int d : axis_)
                point[d] += w * node_u[d][n];
        }
        Vec3 gap(x[0][row] - point[0], x[1][row] - point[1],
                 x[2][row] - point[2]);
        frame.box.min_image(gap[0], gap[1], gap[2]);
        energy += 0.5 * stiffness_ * gap.norm_squared();
        if (ctx.forces_requested)
            for (int d = 0; d < 3; ++d)
                f[d][row] -= stiffness_ * gap[d];
        for (int v = 0; v < 6; ++v)
            virial[v] -= stiffness_ * gap[kVoigt[v][0]] * gap[kVoigt[v][1]];
        for (int a = 0; a < nodes.cols(); ++a)
            for (const int d : axis_)
                node_f[d][nodes(t, a)] += weights(t, a) * stiffness_ * gap[d];
    }
    // The driver sums the energy and the stress over the ranks itself.
    frame.meta.get(kEnergy) += energy;
    if (ctx.stress_requested)
        for (int v = 0; v < 6; ++v)
            frame.meta.get(kStress)[v] += virial[v];
    energy_ = energy;
    const std::size_t count = frame.block("nodes").rows();
    double* out = wire_.data();
    for (const int d : axis_)
        out = std::copy_n(node_f[d], count, out);
    out[0] = energy;
    out[1] = evaluated;
    over_ranks(ctx.runtime, std::span(wire_), /*sum=*/true);
    const double* in = wire_.data();
    for (const int d : axis_) {
        std::copy_n(in, count, node_f[d]);
        in += count;
    }
    energy_ = in[0];
    if (in[1] != ties)
        throw std::runtime_error("ContinuumTie: the ranks evaluated "
                                 + std::to_string(std::lround(in[1]))
                                 + " ties instead of " + std::to_string(ties)
                                 + "; an atom was lost or is owned twice");
}

} // namespace ATV::cpu
