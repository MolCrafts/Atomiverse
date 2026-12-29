#include "atomiverse/cpu/multiscale/static_continuum_tie.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/internal/reduced_equations.h"
#include "internal/tie_geometry.h"

namespace ATV::cpu
{
namespace
{

struct Attachment
{
    int atom;
    std::span<const int> nodes;
    std::span<const double> weights;
    Vec3 gap;
};

void validate_geometry(const Frame& frame, std::span<const fem::Unknown> fields)
{
    if (frame.nghost() != 0)
        throw std::invalid_argument("StaticContinuumTie needs all atoms on one rank without ghosts");
    internal::validate_ties(frame);
    const auto check = [&](const auto& key, int rows) {
        const auto column = frame.span(key);
        if (column.cols() != 1 ||
            !std::all_of(column.data(), column.data() + rows, [](double x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument("StaticContinuumTie: supply one finite value per row of " +
                                        std::string(key.key));
        }
    };
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
        check(key, frame.nlocal());
    const int count = frame.block("nodes").rows();
    for (const auto& key : fem::kNodePosition)
        check(key, count);
    for (const auto& field : fields)
    {
        check(field.value, count);
        check(field.load, count);
        if (frame.span(field.held).cols() != 1)
            throw std::invalid_argument("StaticContinuumTie: supply one held flag per node and axis");
    }
}

std::vector<Attachment> resolve_ties(Frame& frame)
{
    // Imported frames are already indexed. Raw tag edits can change the mapping
    // without changing the atom count, so check each row before reusing it.
    const int n = frame.nlocal();
    const auto atom_tags = std::as_const(frame).span(kAtom_tag);
    const auto& index = frame.meta.get(kTagIndex);
    bool matches = index.size() == static_cast<std::size_t>(n);
    for (int i = 0; matches && i < n; ++i)
    {
        const auto it = index.find(atom_tags[i]);
        matches = it != index.end() && it->second == i;
    }
    if (!matches)
    {
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, n);
        if (index.size() != static_cast<std::size_t>(n))
            throw std::invalid_argument("StaticContinuumTie: supply unique atom tags");
    }

    const auto tags = frame.span(kTieAtom);
    const auto nodes = frame.span(kTieNodes);
    const auto weights = frame.span(kTieWeights);
    const auto width = static_cast<std::size_t>(nodes.cols());
    const std::array x{frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)};
    std::array<const AccReal*, 3> reference{};
    for (int d = 0; d < 3; ++d)
        reference[d] = frame.span(fem::kNodePosition[d]).data();

    const int count = frame.block("ties").rows();
    std::vector<Attachment> ties;
    ties.reserve(count);
    for (int t = 0; t < count; ++t)
    {
        const auto found = index.find(tags[t]);
        if (found == index.end())
            internal::reject_tie(t, "names atom " + std::to_string(tags[t]) + ", which does not exist");
        const int row = found->second;
        Vec3 offset(x[0][row], x[1][row], x[2][row]);
        for (int a = 0; a < nodes.cols(); ++a)
        {
            if (weights(t, a) == 0)
                continue;
            for (int d = 0; d < 3; ++d)
                offset[d] -= weights(t, a) * reference[d][nodes(t, a)];
        }
        frame.box.min_image(offset[0], offset[1], offset[2]);
        ties.push_back({row, {&nodes(t, 0), width}, {&weights(t, 0), width}, offset});
    }
    return ties;
}

void recover_gaps(std::span<Attachment> ties, const Box& box, const linalg::RealVector& u, int axes)
{
    for (auto& tie : ties)
    {
        for (std::size_t a = 0; a < tie.nodes.size(); ++a)
        {
            if (tie.weights[a] == 0)
                continue;
            for (int d = 0; d < axes; ++d)
                tie.gap[d] -= tie.weights[a] * u(tie.nodes[a] * axes + d);
        }
        Vec3 nearest = tie.gap;
        box.min_image(nearest[0], nearest[1], nearest[2]);
        if ((nearest - tie.gap).norm_squared() != 0)
            throw std::invalid_argument("StaticContinuumTie: nearest image changed at equilibrium");
    }
}

} // namespace

StaticContinuumTie::StaticContinuumTie(fem::StaticProblem problem, double stiffness)
    : problem_(std::move(problem)), stiffness_(stiffness)
{
    if (!(stiffness > 0) || !std::isfinite(stiffness))
        throw std::invalid_argument("StaticContinuumTie needs a finite positive stiffness");
    const auto fields = problem_.unknowns();
    if (fields.size() != 1 && fields.size() != 3)
        throw std::invalid_argument("StaticContinuumTie needs AxialBar or Elasticity");
    for (std::size_t i = 0; i < fields.size(); ++i)
    {
        if (std::string_view(fields[i].value.key) != fem::Elasticity::kUnknowns[i].value.key)
            throw std::invalid_argument("StaticContinuumTie needs AxialBar or Elasticity");
    }
}

double StaticContinuumTie::calc_energy(Frame& frame) const
{
    calc_forces(frame);
    return frame.meta.get(kEnergy);
}

void StaticContinuumTie::calc_forces(Frame& frame) const
{
    const auto fields = problem_.unknowns();
    const int axes = static_cast<int>(fields.size());
    validate_geometry(frame, fields);
    auto ties = resolve_ties(frame);
    fem::internal::ReducedEquations system(problem_, frame);
    for (const auto& tie : ties)
    {
        for (int d = 0; d < axes; ++d)
            system.add_spring(tie.nodes, tie.weights, d, stiffness_, tie.gap[d]);
    }
    system.solve();
    const auto& u = system.values();
    recover_gaps(ties, frame.box, u, axes);
    const auto ku = system.internal_forces();

    auto& nodes = frame.block("nodes");
    for (int d = 0; d < 3; ++d)
    {
        for (const auto& key : {kNodeTieForce[d], kNodeReaction[d]})
        {
            if (!nodes.contains(key.key))
                nodes.insert(key.key, {.dtype = key.dtype});
        }
    }
    system.scatter(frame);
    const std::array force{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    std::array<AccReal*, 3> q{};
    for (int d = 0; d < 3; ++d)
    {
        q[d] = frame.span(kNodeTieForce[d]).data();
        std::fill_n(q[d], nodes.rows(), 0.0);
        std::fill_n(force[d].data(), frame.nlocal(), 0.0);
    }
    double stored = 0;
    for (const auto& tie : ties)
    {
        stored += 0.5 * stiffness_ * tie.gap.norm_squared();
        const Vec3 pull = tie.gap * stiffness_;
        for (int d = 0; d < 3; ++d)
            force[d][tie.atom] -= pull[d];
        for (std::size_t a = 0; a < tie.nodes.size(); ++a)
        {
            if (tie.weights[a] != 0)
            {
                for (int d = 0; d < 3; ++d)
                    q[d][tie.nodes[a]] += tie.weights[a] * pull[d];
            }
        }
    }
    double work = 0;
    for (int d = 0; d < 3; ++d)
    {
        const auto reaction = frame.span(kNodeReaction[d]);
        if (d >= axes)
        {
            // A rigid transverse axis has neither strain nor applied load.
            for (int n = 0; n < nodes.rows(); ++n)
                reaction[n] = -q[d][n];
            continue;
        }
        const auto load = frame.span(fields[d].load);
        for (int n = 0; n < nodes.rows(); ++n)
        {
            const int i = n * axes + d;
            stored += 0.5 * u(i) * ku(i);
            work += load[n] * u(i);
            reaction[n] = ku(i) - load[n] - q[d][n];
        }
    }
    frame.meta.upsert_serializable(kStoredEnergy.key, stored);
    frame.meta.get(kEnergy) = stored - work;
}

} // namespace ATV::cpu
