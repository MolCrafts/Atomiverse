/// @file cpu/frame/internal/frame_evaluation.h
#pragma once

#include <exception>

namespace ATV::cpu::internal
{
// Preparation and Frame exchange can fail outside the solve. Methods that
// grant access to their result cache invalidate it on any of these failures.
template <class Method>
class FrameEvaluation
{
  public:
    explicit FrameEvaluation(Method& method) : method_(method) {}
    ~FrameEvaluation()
    {
        if (std::uncaught_exceptions() > exceptions_)
            invalidate(method_);
    }

    // Python may reject a Frame before entering the native run.
    static void invalidate(Method& method) noexcept
    {
        if constexpr (requires { method.invalidate_results(); })
        {
            static_assert(noexcept(method.invalidate_results()), "Frame cleanup must not throw during unwinding");
            method.invalidate_results();
        }
    }

    FrameEvaluation(const FrameEvaluation&) = delete;
    FrameEvaluation& operator=(const FrameEvaluation&) = delete;

  private:
    Method& method_;
    int exceptions_ = std::uncaught_exceptions();
};
} // namespace ATV::cpu::internal
