#include "atomiverse/cpu/multiscale/molpy_exchange.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/cpu/finite_element/molpy_exchange.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/continuum_tie.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"

namespace ATV::cpu
{

namespace
{

bool has_node_column(const molrs::FrameRef& frame, const char* key)
{
    return std::ranges::any_of(molrs::frame_block_columns(frame, "nodes"),
                               [&](const rust::String& name) { return std::string(name) == key; });
}

void read_ties(const molrs::FrameRef& src, Frame& out)
{
    const auto atom = molrs::frame_column_i32(src, "ties", "atom");
    const auto nodes = molrs::frame_column_u64(src, "ties", "nodes");
    const auto weights = molrs::frame_column_f64(src, "ties", "weights");
    const std::size_t rows = atom.size();
    if (rows == 0 || rows != static_cast<std::size_t>(molrs::frame_block_n_rows(src, "ties")) || nodes.empty() ||
        nodes.size() % rows != 0 || weights.size() != nodes.size())
    {
        throw std::invalid_argument("solid_from_molpy: 'nodes' and 'weights' of the ties need one row "
                                    "per atom and the same width");
    }
    const int width = static_cast<int>(nodes.size() / rows);
    Block ties(static_cast<int>(rows));
    ties.insert(kTieAtom.key, {.dtype = kTieAtom.dtype});
    ties.insert(kTieNodes.key, {.dtype = kTieNodes.dtype, .cols = width});
    ties.insert(kTieWeights.key, {.dtype = kTieWeights.dtype, .cols = width});
    out.blocks.emplace("ties", std::move(ties));
    std::ranges::copy(atom, out.span(kTieAtom).data());
    std::ranges::copy(weights, out.span(kTieWeights).data());
    int* node = out.span(kTieNodes).data();
    for (const std::uint64_t n : nodes)
    {
        if (n > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("solid_from_molpy: a tie names node " + std::to_string(n));
        *node++ = static_cast<int>(n);
    }
}

} // namespace

Frame solid_from_molpy(const molrs::FrameRef& src)
{
    if (!molrs::frame_has_block(src, "nodes"))
        throw std::invalid_argument("solid_from_molpy: the frame has no 'nodes' block");
    std::vector<fem::Unknown> moving;
    for (const fem::Unknown& unknown : fem::Elasticity::kUnknowns)
    {
        if (has_node_column(src, unknown.value.key))
            moving.push_back(unknown);
    }
    Frame out = fem::from_molpy(src, moving);
    for (int d = 0; d < 3; ++d)
    {
        for (const auto& key : {kNodeVelocity[d], kNodeTieForce[d]})
        {
            out.block("nodes").insert(key.key, {.dtype = key.dtype});
            if (has_node_column(src, key.key))
            {
                const auto values = molrs::frame_column_f64(src, "nodes", key.key);
                if (values.size() != static_cast<std::size_t>(out.block("nodes").rows()))
                {
                    throw std::invalid_argument("solid_from_molpy: '" + std::string(key.key) +
                                                "' needs one value per node");
                }
                std::ranges::copy(values, out.span(key).data());
            }
        }
    }
    if (molrs::frame_has_block(src, "ties"))
        read_ties(src, out);
    return out;
}

void solid_to_molpy(const Frame& src, molrs::FrameRef& dst)
{
    const auto rows = static_cast<std::size_t>(src.block("nodes").rows());
    const auto write = [&](const ColKey<AccReal>& key) {
        molrs::frame_set_column_f64(dst, "nodes", key.key, {src.span(key).data(), rows});
    };
    for (int d = 0; d < 3; ++d)
    {
        write(fem::kNodePosition[d]);
        write(kNodeVelocity[d]);
        write(kNodeTieForce[d]);
        if (src.has("nodes", fem::Elasticity::kUnknowns[d].value.key))
            write(fem::Elasticity::kUnknowns[d].value);
    }
}

} // namespace ATV::cpu
