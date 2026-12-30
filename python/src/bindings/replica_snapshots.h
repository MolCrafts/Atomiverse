#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <utility>
#include <vector>

namespace ATV::python
{
// A slot is immutable between runs. Keep an export only on a repeat read:
// a caller sampling once per run pays for just the Frame it receives.
class ReplicaSnapshots
{
  public:
    void clear() { slots_.clear(); }

    template <class Ladder>
    nb::object read(const Ladder& driver, int index, const nb::object& prototype)
    {
        const auto slot = static_cast<std::size_t>(index);
        if (slot < slots_.size() && slots_[slot].frame.is_valid())
            return slots_[slot].frame.attr("copy")();

        const auto frame = driver.replica(index);
        auto copy = prototype.attr("copy")();
        cpu::to_molpy(frame, *borrow_molpy_frame(copy));
        slots_.resize(driver.assignment().size());
        auto& entry = slots_[slot];
        if (!entry.seen)
        {
            entry.seen = true;
            return copy;
        }
        // Never expose the retained buffers, even through writable column views.
        entry.frame = std::move(copy);
        return entry.frame.attr("copy")();
    }

  private:
    struct Slot
    {
        bool seen = false;
        nb::object frame;
    };
    std::vector<Slot> slots_;
};
} // namespace ATV::python
