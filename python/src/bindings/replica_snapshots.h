#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <utility>
#include <vector>

namespace ATV::python
{
// Between runs a slot is immutable. Export it once in caller order and units,
// then deep-copy the private Frame so even writable column views are detached.
class ReplicaSnapshots
{
  public:
    void clear() { slots_.clear(); }

    template <class Ladder>
    nb::object read(const Ladder& driver, int index, const nb::object& prototype)
    {
        const auto slot = static_cast<std::size_t>(index);
        if (slot >= slots_.size() || !slots_[slot].is_valid())
        {
            const auto frame = driver.replica(index);
            auto copy = prototype.attr("copy")();
            cpu::to_molpy(frame, *borrow_molpy_frame(copy));
            slots_.resize(driver.assignment().size());
            slots_[slot] = std::move(copy);
        }
        return slots_[slot].attr("copy")();
    }

  private:
    std::vector<nb::object> slots_;
};
} // namespace ATV::python
