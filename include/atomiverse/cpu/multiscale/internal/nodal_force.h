/// @file cpu/multiscale/internal/nodal_force.h
/// @brief Scheduling contract for components that update forces on solid nodes.
#pragma once

#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::multiscale::internal
{

// A projected step owns the nodal forces exclusively. Inspect the contract
// without pulling a particular solid or its element assembly into every MD run.
class NodalForce : public Bias
{
  private:
    friend bool projects_nodes(const Component* component);
    [[nodiscard]] virtual bool projects_nodes_() const { return false; }
};

[[nodiscard]] inline bool projects_nodes(const Component* component)
{
    const auto* force = dynamic_cast<const NodalForce*>(component);
    return (force != nullptr) && force->projects_nodes_();
}

} // namespace ATV::cpu::multiscale::internal
