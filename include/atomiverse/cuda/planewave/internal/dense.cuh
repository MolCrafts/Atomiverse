#pragma once

#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/device/compat/cusolverDn.h"
#if defined(__linux__) && !defined(ATV_GPU_HIP)
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#endif

namespace ATV::cuda::pw::internal {

// The low-band Gamma graph uses neither dense library. Resolve the vendor
// entry points together at the first handle setup, before graph capture.
// Keep the libraries resident for the lifetime of all handles and graphs.
struct DenseLibraries {
#if defined(__linux__) && !defined(ATV_GPU_HIP)
  private:
    static void* open(const std::string& name) {
        void* handle = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle)
            throw std::runtime_error(dlerror());
        return handle;
    }

    template <class Function>
    static Function resolve(void* handle, const char* name) {
        auto* symbol = dlsym(handle, name);
        if (!symbol)
            throw std::runtime_error(dlerror());
        return reinterpret_cast<Function>(symbol);
    }

#define ATV_PW_STRING_IMPL(x) #x
#define ATV_PW_STRING(x) ATV_PW_STRING_IMPL(x)
    void* blas = open("libcublas.so." + std::to_string(CUBLAS_VER_MAJOR));
    void* solver = open("libcusolver.so." + std::to_string(CUSOLVER_VER_MAJOR));

  public:
#define ATV_PW_ENTRY(lib, name) \
    decltype(&::name) name = resolve<decltype(&::name)>(lib, ATV_PW_STRING(name))
#else
#define ATV_PW_ENTRY(lib, name) static constexpr auto name = &::name
#endif
    ATV_PW_ENTRY(blas, cublasCreate);
    ATV_PW_ENTRY(blas, cublasDestroy);
    ATV_PW_ENTRY(blas, cublasDznrm2);
    ATV_PW_ENTRY(blas, cublasGetPointerMode);
    ATV_PW_ENTRY(blas, cublasGetStream);
    ATV_PW_ENTRY(blas, cublasSetPointerMode);
    ATV_PW_ENTRY(blas, cublasSetStream);
    ATV_PW_ENTRY(blas, cublasZaxpy);
    ATV_PW_ENTRY(blas, cublasZcopy);
    ATV_PW_ENTRY(blas, cublasZdscal);
    ATV_PW_ENTRY(blas, cublasZgemm);
    ATV_PW_ENTRY(blas, cublasZgemv);
    ATV_PW_ENTRY(solver, cusolverDnCreate);
    ATV_PW_ENTRY(solver, cusolverDnDestroy);
    ATV_PW_ENTRY(solver, cusolverDnSetStream);
    ATV_PW_ENTRY(solver, cusolverDnZheevd);
    ATV_PW_ENTRY(solver, cusolverDnZheevd_bufferSize);
#ifndef ATV_GPU_HIP
    ATV_PW_ENTRY(solver, cusolverDnCreateParams);
    ATV_PW_ENTRY(solver, cusolverDnDestroyParams);
    ATV_PW_ENTRY(solver, cusolverDnXsyevBatched);
    ATV_PW_ENTRY(solver, cusolverDnXsyevBatched_bufferSize);
#endif
#undef ATV_PW_ENTRY
#undef ATV_PW_STRING
#undef ATV_PW_STRING_IMPL
};

inline const DenseLibraries& dense() {
    static const DenseLibraries libraries;
    return libraries;
}

} // namespace ATV::cuda::pw::internal
