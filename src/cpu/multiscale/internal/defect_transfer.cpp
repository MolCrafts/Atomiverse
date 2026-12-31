/// @file cpu/multiscale/internal/defect_transfer.cpp
/// @brief Assign integer charges by centroid and lift their difference from Whitney area transfer.
#include "atomiverse/cpu/multiscale/internal/defect_transfer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{

namespace
{
double local_cost(const WhitneyPatch& patch)
{
    const auto cost = std::scalbn(patch.cost, patch.cost_exponent);
    if (patch.cost != 0 && !(cost >= std::numeric_limits<double>::min() && cost <= std::numeric_limits<double>::max()))
        throw std::invalid_argument("DefectTransfer cannot represent the local squared norm");
    return static_cast<double>(cost);
}
} // namespace

std::vector<DefectTransfer::Face> DefectTransfer::oriented_faces(const DefectMesh& mesh)
{
    std::vector<Face> faces(mesh.faces().size());
    for (std::size_t f = 0; f < faces.size(); ++f)
    {
        const auto& v = mesh.faces()[f];
        for (int i = 0; i < 3; ++i)
            faces[f][i] = {mesh.face_edges()[f][i], v[i] < v[(i + 1) % 3] ? 1 : -1, mesh.points()[v[i]]};
    }
    return faces;
}

DefectTransfer::DefectTransfer(const DefectMesh& source, const DefectMesh& target)
    : DefectTransfer(source, target, std::nullopt, {})
{
}

DefectTransfer::DefectTransfer(const DefectMesh& source, const DefectMesh& target, std::span<const int> core_faces,
                               double budget)
    : DefectTransfer(source, target, budget, core_faces)
{
}

DefectTransfer::DefectTransfer(const DefectMesh& source, const DefectMesh& target, std::optional<double> budget,
                               std::span<const int> core_faces)
    : overlay_(source, target), source_edges_(source.edges().size()), source_(oriented_faces(source)),
      target_(oriented_faces(target)), rows_(target_.size()), field_(target.edges().size()), moments_(target_.size())
{
    if (budget)
    {
        if (core_faces.empty())
            throw std::invalid_argument("DefectTransfer needs at least one possible core face");
        for (int f : core_faces)
        {
            if (f < 0 || static_cast<std::size_t>(f) >= source_.size() || local_.contains(f))
                throw std::invalid_argument("DefectTransfer needs distinct source face rows");
            auto correction = defect_radius(target, overlay_.face(f), overlay_.owner(f), 1, *budget);
            local_cost(correction.selected);
            local_.emplace(f, std::move(correction));
        }
    }
    else
    {
        lift_.emplace(target);
        curl_.resize(target_.size());
    }

    // Write T2 - W2 as paired contributions. Even a tiny off-owner overlap
    // survives when the owner's area fraction rounds to one.
    for (std::size_t f = 0; f < source_.size(); ++f)
    {
        const int owner = overlay_.owner(f);
        const int index = static_cast<int>(f);
        rows_[owner].owned.push_back(index);
        if (!lift_)
            continue;
        for (const auto& [row, weight] : overlay_.face(f))
        {
            if (row != owner && weight > 0)
            {
                rows_[owner].balance.push_back({index, weight});
                rows_[row].balance.push_back({index, -weight});
            }
        }
    }
}

const DefectRadius& DefectTransfer::local_correction(int source_face) const
{
    const auto it = local_.find(source_face);
    if (it == local_.end())
        throw std::invalid_argument("DefectTransfer needs a prepared local correction for this source face");
    return it->second;
}

double DefectTransfer::apply_local(std::span<const int> charge)
{
    std::ranges::fill(field_, 0);
    const auto first = std::ranges::find_if(charge, [](int q) { return q != 0; });
    if (first == charge.end())
        return 0;
    if ((*first != 1 && *first != -1) || std::any_of(first + 1, charge.end(), [](int q) { return q != 0; }))
        throw std::invalid_argument("DefectTransfer needs at most one unit charge for a local reaction bound");
    const auto& patch = local_correction(static_cast<int>(first - charge.begin())).selected;
    for (const auto& [edge, value] : patch.edges)
        field_[edge] = *first * value;
    return local_cost(patch);
}

void DefectTransfer::check_source(std::span<const DefectSlip> slip, std::span<const int> charge) const
{
    // The phase magnitude is below 2^29. Test the endpoint sign separately
    // so that adding a tiny elastic part to a large slip cannot lose it.
    constexpr std::int64_t limit = 1LL << 30;
    for (const auto& [whole, elastic] : slip)
    {
        if (whole < -limit || whole > limit || !(std::abs(elastic) < 0.5 - 1e-7) || (whole == limit && elastic >= 0) ||
            (whole == -limit && elastic <= 0))
            throw std::invalid_argument("DefectTransfer needs resolved source slips and elastic differences");
    }

    for (std::size_t f = 0; f < source_.size(); ++f)
    {
        std::int64_t whole = 0;
        long double elastic = 0;
        for (const auto& side : source_[f])
        {
            whole += side.sign * slip[side.edge].slip;
            elastic += side.sign * slip[side.edge].elastic;
        }
        if (-whole != charge[f] || std::abs(elastic - charge[f]) > 1e-11L)
            throw std::invalid_argument("DefectTransfer needs matching integer and elastic face circulations");
    }
}

void DefectTransfer::distribute(std::span<const int> charge)
{
    for (std::size_t t = 0; t < rows_.size(); ++t)
    {
        if (lift_)
        {
            CompensatedSum residual;
            for (const auto& [s, weight] : rows_[t].balance)
                residual.add(charge[s] * weight);
            curl_[t] = residual.value();
        }

        // Each checked triangle carries at most one period, and DefectMesh
        // bounds the number of source faces by INT_MAX.
        auto& moment = moments_[t];
        moment = {};
        std::array<CompensatedSum, 2> first;
        for (int s : rows_[t].owned)
        {
            const int q = charge[s];
            if (q == 0)
                continue;
            moment.charge += q;
            ++moment.count;
            // Subtract the centroid sums before rounding either centroid.
            for (int i = 0; i < 3; ++i)
            {
                for (int axis = 0; axis < 2; ++axis)
                {
                    first[axis].add(q * source_[s][i].start[axis]);
                    first[axis].add(-q * target_[t][i].start[axis]);
                }
            }
        }
        for (int axis = 0; axis < 2; ++axis)
        {
            CompensatedSum scaled;
            scaled.add(first[axis], 1.L / 3);
            moment.dipole[axis] = scaled.value();
        }
    }
}

double DefectTransfer::transfer(std::span<const DefectSlip> slip, std::span<const int> charge, std::span<double> edges,
                                std::span<DefectMoment> moments)
{
    if (slip.size() != source_edges_ || charge.size() != source_.size() || edges.size() != field_.size() ||
        moments.size() != moments_.size())
        throw std::invalid_argument("DefectTransfer needs one value per source and target edge and face");
    check_source(slip, charge);
    distribute(charge);
    const double energy = lift_ ? lift_->solve(curl_, field_) : apply_local(charge);
    for (std::size_t e = 0; e < field_.size(); ++e)
    {
        CompensatedSum integral;
        integral.add(field_[e]);
        for (const auto& [row, weight] : overlay_.edge(e))
            integral.add_product(weight, slip[row].elastic);
        field_[e] = integral.value();
    }
    for (std::size_t t = 0; t < target_.size(); ++t)
    {
        CompensatedSum error;
        error.add(-moments_[t].charge);
        for (const auto& side : target_[t])
            error.add(side.sign * field_[side.edge]);
        if (std::abs(error.value()) > 1e-10)
            throw std::invalid_argument("DefectTransfer could not resolve the target face circulation");
    }
    std::ranges::copy(field_, edges.begin());
    std::ranges::copy(moments_, moments.begin());
    return energy;
}

} // namespace ATV::cpu::multiscale::internal
