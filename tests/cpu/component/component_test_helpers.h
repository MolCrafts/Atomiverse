/// @file tests/cpu/component/component_test_helpers.h
/// @brief Shared stub for the tests of the component base classes in
///        cpu/component/.
#pragma once

#include <string>

#include "atomiverse/cpu/component/component.h"

namespace atv_test::component
{

/// @brief Minimal concrete subclass of a component base class: it overrides
///        only the pure virtuals, so every other answer is the base's own.
template <typename Base>
class ProbeStub : public Base
{
  public:
    // NOLINTNEXTLINE(modernize-use-string-view): the interface of a component returns a string
    [[nodiscard]] std::string name() const override { return "probe_stub"; }
    void launch(const ATV::cpu::LaunchContext& ctx) override { (void)ctx; }
};

} // namespace atv_test::component
