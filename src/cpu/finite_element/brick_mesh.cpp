#include "atomiverse/cpu/finite_element/brick_mesh.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::fem
{

void add_brick_mesh(Frame& frame, const Element& element, std::array<int, 3> counts, std::array<double, 3> lower,
                    std::array<double, 3> upper)
{
    if (frame.blocks.contains("nodes") || frame.blocks.contains("elements"))
        throw std::invalid_argument("add_brick_mesh requires a frame without nodes or elements");
    if (!dynamic_cast<const LinearHexahedron*>(&element) && !dynamic_cast<const QuadraticHexahedron*>(&element))
        throw std::invalid_argument("add_brick_mesh requires a LinearHexahedron or QuadraticHexahedron");

    // Bound each partial product. Each edge family has fewer rows than the
    // vertices, so the subsequent sum of four counts fits in int64_t.
    constexpr auto kMaxRows = std::numeric_limits<int>::max();
    std::int64_t vertices = 1;
    for (int d = 0; d < 3; ++d)
    {
        if (counts[d] <= 0 || !std::isfinite(lower[d]) || !std::isfinite(upper[d]) || lower[d] >= upper[d])
            throw std::invalid_argument("add_brick_mesh needs positive counts and finite increasing bounds");
        vertices *= std::int64_t{counts[d]} + 1;
        if (vertices > kMaxRows)
            throw std::overflow_error("add_brick_mesh exceeds the node row range");
    }
    const int order = element.order();
    std::int64_t rows = vertices;
    if (order == 2)
    {
        for (const int count : counts)
            rows += vertices / (count + 1) * count;
        if (rows > kMaxRows)
            throw std::overflow_error("add_brick_mesh exceeds the node row range");
    }

    std::array<std::vector<double>, 3> coordinate;
    for (int d = 0; d < 3; ++d)
    {
        const int intervals = order * counts[d];
        auto& axis = coordinate[d];
        axis.resize(intervals + 1);
        axis[0] = lower[d];
        for (int i = order; i <= intervals; i += order)
        {
            axis[i] = std::lerp(lower[d], upper[d], static_cast<double>(i) / intervals);
            // Interpolating half steps independently can move a midside node
            // off the midpoint of the stored corners by a full rounding step.
            if (order == 2)
                axis[i - 1] = std::midpoint(axis[i - 2], axis[i]);
        }
        for (int i = 1; i <= intervals; ++i)
        {
            if (!(axis[i] > axis[i - 1]))
                throw std::invalid_argument("add_brick_mesh needs distinct coordinates along each axis");
        }
    }

    // Number slabs along the longest axis to keep the matrix bandwidth
    // proportional to the cross section. Each slab starts with a plane of
    // vertices, then the b and c edges in that plane and the edges to the
    // next plane. The last plane has no outgoing edges.
    const int a = static_cast<int>(std::ranges::max_element(counts) - counts.begin());
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    const int height = counts[b] + 1;
    const int width = counts[c] + 1;
    const int plane = height * width;
    const int in_plane = plane + (order - 1) * (counts[b] * width + height * counts[c]);
    const int stride = in_plane + (order - 1) * plane;

    BlockMap mesh;
    auto& nodes = mesh.try_emplace("nodes", static_cast<int>(rows)).first->second;
    for (const auto& key : kNodePosition)
        nodes.insert(key.key, {.dtype = key.dtype});
    auto* const x = nodes.span(kNodePosition[a]).data();
    auto* const y = nodes.span(kNodePosition[b]).data();
    auto* const z = nodes.span(kNodePosition[c]).data();
    int row = 0;
    for (int i = 0; i <= counts[a]; ++i)
    {
        const auto write_plane = [&](int axial, int along_b, int along_c) {
            for (int j = 0; j < height - along_b; ++j)
            {
                for (int k = 0; k < width - along_c; ++k)
                {
                    x[row] = coordinate[a][order * i + axial];
                    y[row] = coordinate[b][order * j + along_b];
                    z[row] = coordinate[c][order * k + along_c];
                    ++row;
                }
            }
        };
        write_plane(0, 0, 0);
        if (order == 2)
        {
            write_plane(0, 1, 0);
            write_plane(0, 0, 1);
            if (i < counts[a])
                write_plane(1, 0, 0);
        }
    }

    // A half-integer reference coordinate selects the edge family. Its
    // integer part names the lower endpoint. Translating these local offsets
    // gives identical IDs on both sides of a face in O(nodes + cells) time.
    struct Offset
    {
        int base;
        int pitch;
    };
    std::vector<Offset> offsets;
    offsets.reserve(element.nodes().size());
    for (const Vec3& point : element.nodes())
    {
        const int i = static_cast<int>(2 * point[a]);
        const int j = static_cast<int>(2 * point[b]);
        const int k = static_cast<int>(2 * point[c]);
        const int pitch = width - k % 2;
        const int group = (i % 2) * in_plane + (j % 2) * plane + (k % 2) * (plane + counts[b] * width);
        offsets.push_back({(i / 2) * stride + group + (j / 2) * pitch + k / 2, pitch});
    }
    const int cells = counts[a] * counts[b] * counts[c];
    auto& elements = mesh.try_emplace("elements", cells).first->second;
    elements.insert(kElementNodes.key, {.dtype = kElementNodes.dtype, .cols = static_cast<int>(offsets.size())});
    auto* const connectivity = elements.span(kElementNodes).data();
    std::size_t entry = 0;
    for (int i = 0; i < counts[a]; ++i)
    {
        for (int j = 0; j < counts[b]; ++j)
        {
            for (int k = 0; k < counts[c]; ++k)
            {
                for (const auto& [base, pitch] : offsets)
                    connectivity[entry++] = i * stride + j * pitch + k + base;
            }
        }
    }
    frame.blocks.merge(mesh);
}

} // namespace ATV::cpu::fem
