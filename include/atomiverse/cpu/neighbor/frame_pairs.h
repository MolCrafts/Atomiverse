/// @file cpu/neighbor/frame_pairs.h
/// @brief Neighbor list of a Frame that no driver runs.
#pragma once

#include <memory>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu
{

class CellList;
template <class Strategy>
class NeighborList;

/// @brief Positions of a Frame with their periodic images and one list.
///
/// For a calculation on its own geometry, such as `md::QEq::run`. The images come
/// from the communicator and the pairs from `CellList`, as in a driver. Rows keep
/// their order. A Frame without a cell has no images.
class FramePairs
{
  public:
    /// @param frame Atoms and cell. Only the positions are read.
    /// @param reach Distance the list covers [length of the Frame] (> 0).
    /// @param mode List to publish.
    FramePairs(const Frame& frame, double reach, NeighborListMode mode);
    /// @brief Build a full snapshot list with a registered provider.
    /// @param frame Atoms and cell. Only the positions are read.
    /// @param neighbor Dedicated provider, borrowed until this snapshot is destroyed.
    FramePairs(const Frame& frame, NeighborList<CellList>& neighbor);
    ~FramePairs();
    FramePairs(const FramePairs&) = delete;
    FramePairs& operator=(const FramePairs&) = delete;

    /// @return Context with the published list and the Frame of positions.
    [[nodiscard]] LaunchContext context();

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cpu
