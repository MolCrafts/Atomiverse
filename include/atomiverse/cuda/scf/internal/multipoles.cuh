#pragma once
#ifndef ATV_GPU_HIP
#include "atomiverse/cuda/component/observer.cuh"
#include <cublas_v2.h>
namespace ATV::cpu {
class Frame;
}
namespace ATV::cuda::scf {
struct SCFWorkspace;
class RHF;
namespace internal {
struct Multipoles {
    double* device = nullptr;
    double* host = nullptr;
    cublasHandle_t blas = nullptr;
    Multipoles() = default;
    Multipoles(const Multipoles&) = delete;
    Multipoles& operator=(const Multipoles&) = delete;
    ~Multipoles();
    void prepare(const SCFWorkspace&, cudaStream_t);
    void enqueue(const SCFWorkspace&, cudaStream_t);
    void publish(cpu::Frame&) const;
};

class MultipoleObserver final : public cuda::Observer {
    RHF& source_;
    cpu::Frame* output_ = nullptr;

  public:
    explicit MultipoleObserver(RHF& source) : source_(source) {}
    std::string name() const override { return "rhf_multipoles"; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::evaluate::Phase::finalize, 0)};
    }
    void bind_frame(cpu::Frame& frame);
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
};
} // namespace internal
} // namespace ATV::cuda::scf
#endif
