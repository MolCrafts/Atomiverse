// CDIIS units honor the requested qualification width even when another
// translation unit's static setup changes the OpenMP default before main.
#pragma once
#include <cstdlib>
#include <string>
#include <gtest/gtest.h>
#ifdef _OPENMP
#include <omp.h>
#endif
namespace cdiis_test {
struct Threads {
#ifdef _OPENMP
    const int previous=omp_get_max_threads();
    Threads() {
        const char* value=std::getenv("OMP_NUM_THREADS");
        const int requested=value?std::stoi(value):previous;
        omp_set_num_threads(requested);
        int observed=0;
        #pragma omp parallel
        {
            #pragma omp single
            observed=omp_get_num_threads();
        }
        EXPECT_EQ(observed,requested);
        ::testing::Test::RecordProperty("observed_omp_threads",observed);
    }
    ~Threads() { omp_set_num_threads(previous); }
#endif
};
} // namespace cdiis_test
