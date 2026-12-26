#include "atomiverse/cpu/multiscale/continuum_tie.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_set>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

namespace ATV::cpu {

namespace {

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
    if (multi_rank_dd(ctx.runtime))
        throw std::runtime_error(
            "ContinuumTie: spatial decomposition is unsupported");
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
    const TagInt* tag = frame.span(kAtom_tag).data();
    const std::unordered_set<TagInt> tags(tag, tag + frame.nlocal());
    for (int t = 0; t < ties; ++t) {
        if (!tags.contains(atom[t]))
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
    const auto& row_of = frame.meta.get(kTagIndex);
    const int ties = frame.block("ties").rows();
    double energy = 0;
    for (int t = 0; t < ties; ++t) {
        Vec3 point;
        for (int a = 0; a < nodes.cols(); ++a) {
            const int n = nodes(t, a);
            const double w = weights(t, a);
            for (int d = 0; d < 3; ++d)
                point[d] += w * node_x[d][n];
            for (const int d : axis_)
                point[d] += w * node_u[d][n];
        }
        const int row = row_of.at(atom[t]);
        Vec3 gap(x[0][row] - point[0], x[1][row] - point[1],
                 x[2][row] - point[2]);
        frame.box.min_image(gap[0], gap[1], gap[2]);
        energy += 0.5 * stiffness_ * gap.norm_squared();
        if (ctx.forces_requested)
            for (int d = 0; d < 3; ++d)
                f[d][row] -= stiffness_ * gap[d];
        for (int a = 0; a < nodes.cols(); ++a)
            for (const int d : axis_)
                node_f[d][nodes(t, a)] += weights(t, a) * stiffness_ * gap[d];
    }
    energy_ = energy;
    frame.meta.get(kEnergy) += energy;
}

} // namespace ATV::cpu
