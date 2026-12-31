#include "atomiverse/cpu/finite_element/molpy_exchange.h"

#include "atomiverse/cpu/finite_element/rigid_plane.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "rust/cxx.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "atomiverse/cpu/finite_element/internal/j2_return.h"

namespace ATV::cpu::fem
{

namespace
{

constexpr std::uint64_t kMaxInt = std::numeric_limits<int>::max();

int row_count(const molrs::FrameRef& src, const char* block)
{
    if (!molrs::frame_has_block(src, block))
        throw std::invalid_argument("fem::from_molpy: the frame has no '" + std::string(block) + "' block");
    const std::int64_t rows = molrs::frame_block_n_rows(src, block);
    if (rows <= 0 || static_cast<std::uint64_t>(rows) > kMaxInt)
    {
        throw std::invalid_argument("fem::from_molpy: the block '" + std::string(block) + "' has " +
                                    std::to_string(rows) + " rows");
    }
    return static_cast<int>(rows);
}

/// Insert a scalar column and fill it with the values of the molpy column.
template <typename T, typename Values>
void insert_column(Frame& dst, const ColKey<T>& key, const Values& values)
{
    auto& block = dst.block(key.block);
    if (values.size() != static_cast<std::size_t>(block.rows()))
    {
        const char* unit = std::string_view(key.block) == "nodes" ? "node" : "row";
        throw std::invalid_argument("fem::from_molpy: the column '" + std::string(key.block) + "." + key.key +
                                    "' needs one value per " + unit);
    }
    block.insert(key.key, {.dtype = key.dtype});
    std::copy(values.begin(), values.end(), dst.span(key).data());
}

void copy_node_positions(const molrs::FrameRef& src, Frame& mesh)
{
    for (const auto& axis : kNodePosition)
        insert_column(mesh, axis, molrs::frame_column_f64(src, axis.block, axis.key));
}

} // namespace

void internal::read_j2_history(const molrs::FrameRef& src, Frame& mesh)
{
    mesh.blocks.emplace("j2", Block(row_count(src, "j2")));
    const auto read = [&](const ColKey<AccReal>& key) {
        insert_column(mesh, key, molrs::frame_column_f64(src, key.block, key.key));
    };
    for (const auto& key : kPlastic)
        read(key);
    read(kAlpha);
    const auto columns = molrs::frame_block_columns(src, "j2");
    for (const auto& key : kStress)
    {
        if (std::ranges::any_of(columns, [&](const rust::String& name) { return std::string(name) == key.key; }))
            read(key);
    }
}

void internal::read_node_positions(const molrs::FrameRef& src, Frame& mesh)
{
    mesh.blocks.emplace("nodes", Block(row_count(src, "nodes")));
    copy_node_positions(src, mesh);
}

Frame from_molpy(const molrs::FrameRef& src, std::span<const Unknown> unknowns, bool contact)
{
    Frame dst;
    dst.blocks.emplace("nodes", Block(row_count(src, "nodes")));
    dst.blocks.emplace("elements", Block(row_count(src, "elements")));
    copy_node_positions(src, dst);
    const auto real = [&](const ColKey<AccReal>& key) {
        insert_column(dst, key, molrs::frame_column_f64(src, key.block, key.key));
    };
    for (const auto& [value, load, held] : unknowns)
    {
        real(value);
        real(load);
        insert_column(dst, held, molrs::frame_column_i32(src, held.block, held.key));
    }

    if (dst.has("nodes", Conduction::kUnknowns[0].value.key) && molrs::frame_has_block(src, kHeatFlux.block))
    {
        dst.blocks.emplace(kHeatFlux.block, Block(row_count(src, kHeatFlux.block)));
        for (const auto& key : {kHeatElement, kHeatFace})
        {
            try
            {
                insert_column(dst, key, molrs::frame_column_i32(src, key.block, key.key));
            }
            catch (const rust::Error&)
            {
                throw std::invalid_argument(std::string("set heat_flux.") + key.key + " to an int32 column");
            }
        }
        try
        {
            real(kHeatFlux);
        }
        catch (const rust::Error&)
        {
            throw std::invalid_argument("set heat_flux.flux to a float64 column of inward fluxes");
        }
    }

    if (contact)
    {
        try
        {
            insert_column(dst, kContactCandidate, molrs::frame_column_i32(src, "nodes", kContactCandidate.key));
        }
        catch (const rust::Error&)
        {
            throw std::invalid_argument("set nodes.contact_candidate to an int32 column of zeros and ones");
        }
    }

    const auto nodes = molrs::frame_column_u64(src, kElementNodes.block, kElementNodes.key);
    auto& elements = dst.block("elements");
    elements.insert(kElementNodes.key,
                    {.dtype = ColDType::Int, .cols = static_cast<int>(nodes.size() / elements.rows())});
    const auto element_nodes = dst.span(kElementNodes);
    std::size_t i = 0;
    for (int e = 0; e < elements.rows(); ++e)
    {
        for (int a = 0; a < element_nodes.cols(); ++a)
        {
            const std::uint64_t node = nodes[i++];
            if (node > kMaxInt)
            {
                throw std::invalid_argument("fem::from_molpy: element " + std::to_string(e) + " names node " +
                                            std::to_string(node));
            }
            element_nodes(e, a) = static_cast<int>(node);
        }
    }
    return dst;
}

void to_molpy(const Frame& src, molrs::FrameRef& dst, std::span<const Unknown> unknowns, bool contact)
{
    const int rows = src.block("nodes").rows();
    if (molrs::frame_block_n_rows(dst, "nodes") != rows)
        throw std::invalid_argument("fem::to_molpy: the frames have different numbers of nodes");
    const auto write = [&](const ColKey<AccReal>& key) {
        const auto value = src.span(key);
        molrs::frame_set_column_f64(dst, "nodes", key.key, {value.data(), static_cast<std::size_t>(rows)});
    };
    for (const Unknown& unknown : unknowns)
        write(unknown.value);
    if (contact)
    {
        for (const auto& key : kContactResults)
            write(key);
    }
}

} // namespace ATV::cpu::fem
