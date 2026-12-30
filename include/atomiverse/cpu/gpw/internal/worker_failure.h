/// @file Exception propagation for independent GPW tasks.
#pragma once

#include <cstddef>
#include <exception>

namespace ATV::cpu::gpw::internal
{
/// Share one instance across a team. Only the failure path synchronizes.
/// Report the first failed task in input order, regardless of scheduling.
class WorkerFailure
{
  public:
    template <class Op>
    void run(std::size_t task, const Op& op) noexcept
    {
        try
        {
            op();
        }
        catch (...)
        {
#pragma omp critical(atv_gpw_worker_failure)
            {
                if (!error_ || task < first_)
                {
                    first_ = task;
                    error_ = std::current_exception();
                }
            }
        }
    }

    /// Call after the team joins, before consuming any partial results.
    void rethrow() const
    {
        if (error_)
            std::rethrow_exception(error_);
    }

  private:
    std::exception_ptr error_;
    std::size_t first_ = 0;
};
} // namespace ATV::cpu::gpw::internal
