/// @file core/internal/scope_exit.h
/// @brief Undo a temporary change when a scope ends, also when it throws.
#pragma once

#include <utility>

namespace ATV::detail
{

/// @brief Calls `undo` when the scope ends.
///
/// Capture the old value by copy in the lambda, before the change:
///
/// @code
///   const ScopeExit restore([this, old = level_] { level_ = old; });
///   level_ = 3;
/// @endcode
template <typename Undo>
class ScopeExit
{
  public:
    /// @param undo Callable without arguments. It must not throw.
    explicit ScopeExit(Undo undo) : undo_(std::move(undo)) {}
    // NOLINTNEXTLINE(bugprone-exception-escape): after a failed undo the state is unknown and the program has to end
    ~ScopeExit() { undo_(); }
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ScopeExit(ScopeExit&&) = delete;
    ScopeExit& operator=(ScopeExit&&) = delete;

  private:
    Undo undo_;
};

} // namespace ATV::detail
