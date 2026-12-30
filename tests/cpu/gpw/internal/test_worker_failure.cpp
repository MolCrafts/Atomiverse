/// @file Exception propagation from a GPW OpenMP team.
#include "atomiverse/cpu/gpw/internal/worker_failure.h"
#include <gtest/gtest.h>
#include <new>
#include <omp.h>
#include <stdexcept>

using ATV::cpu::gpw::internal::WorkerFailure;

TEST(WorkerFailure, RethrowPreservesWorkerAllocationFailure)
{
    WorkerFailure failure;
#pragma omp parallel num_threads(2)
    {
        const int worker = omp_get_thread_num();
        failure.run(worker, [worker] {
            if (worker == 1)
                throw std::bad_alloc();
        });
    }
    EXPECT_THROW(failure.rethrow(), std::bad_alloc);
}

TEST(WorkerFailure, RethrowSelectsLowestFailedTask)
{
    WorkerFailure failure;
    failure.run(2, [] { throw std::runtime_error("later task"); });
    failure.run(0, [] { throw std::bad_alloc(); });
    failure.run(1, [] { throw std::logic_error("middle task"); });
    EXPECT_THROW(failure.rethrow(), std::bad_alloc);
}
