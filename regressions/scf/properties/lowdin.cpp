// Public RHF/UHF Löwdin replay. PySCF 2.15.1 pins and units in REFERENCE.md.
#include <cmath>
#include <cstdio>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/lowdin.h"
#include "atomiverse/cpu/scf/methods.h"

#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#endif

using namespace ATV;

namespace {
bool check(auto& method, cpu::Frame& frame, const std::vector<double>& charge,
           const std::vector<double>& spin, int unpaired) {
    auto validate = [&](const char* prefix, const auto& q, const auto& sigma) {
        if (q.size() != charge.size() || sigma.size() != spin.size())
            return false;
        double sum_q = 0, sum_spin = 0;
        bool ok = true;
        for (std::size_t i = 0; i < q.size(); ++i) {
            std::printf("%satom %zu q %.17g spin %.17g\n", prefix, i, q[i],
                        sigma[i]);
            sum_q += q[i];
            sum_spin += sigma[i];
            ok &= std::abs(q[i] - charge[i]) <= 1e-6;
            ok &=
                unpaired ? std::abs(sigma[i] - spin[i]) <= 1e-6 : sigma[i] == 0;
        }
        return ok && std::abs(sum_q) <= 1e-10
               && std::abs(sum_spin - unpaired) <= 1e-10;
    };
    method.with_gradient(false);
    method.conv_tol_grad = 1e-12;
    method.run(frame);
    if (!method.converged())
        return false;
    const auto handle = method.result_handle();
    const auto q = cpu::lowdin_charge(handle, frame);
    const auto sigma = cpu::lowdin_spin(handle, frame);
    if (!validate("", q, sigma))
        return false;
#ifdef ATV_HAS_CUDA
    auto compare = [&](auto& gpu) {
        gpu.with_gradient(false).with_lowdin();
        gpu.run(frame);
        const auto result = gpu.result_handle();
        const auto dq = ATV::cuda::lowdin_charge(result, frame);
        const auto ds = ATV::cuda::lowdin_spin(result, frame);
        if (!validate("CUDA ", dq, ds))
            return false;
        for (std::size_t i = 0; i < q.size(); ++i) {
            if (std::abs(dq[i] - q[i]) > 1e-9 * std::abs(q[i])
                || std::abs(ds[i] - sigma[i]) > 1e-9 * std::abs(sigma[i]))
                return false;
        }
        return true;
    };
    if constexpr (requires { method.n_alpha; }) {
        ATV::cuda::scf::UHF gpu{
            method.basis, method.n_alpha, method.n_beta, 0, 1e-12, 200};
        return compare(gpu);
    } else {
        ATV::cuda::scf::RHF gpu{method.basis, 0, 1e-12, 200};
        return compare(gpu);
    }
#else
    return true;
#endif
}
} // namespace

int main() {
    using namespace cpu::scf;
    cpu::Frame water(3);
    cpu::Frame oh(2);
    for (auto* frame : {&water, &oh}) {
        frame->box = cpu::Box::cubic(20.0);
        for (int i = 0; i < frame->nlocal(); ++i) {
            frame->span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
            frame->span(kAtom_x)[i] = frame->span(kAtom_y)[i] =
                frame->span(kAtom_z)[i] = 0;
        }
    }
    water.span(kAtom_z)[0] = 0.1173;
    water.span(kAtom_y)[1] = 0.7572;
    water.span(kAtom_y)[2] = -0.7572;
    water.span(kAtom_z)[1] = water.span(kAtom_z)[2] = -0.4692;
    oh.span(kAtom_z)[1] = 0.96966;

#ifdef ATV_HAS_CUDA
    // Compare both solvers at the geometry the device Frame can represent.
    // Only single mode rounds the reconstructed coordinates to FP32.
    for (auto* frame : {&water, &oh})
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            for (int i = 0; i < frame->nlocal(); ++i) {
                auto& x = frame->span(key)[i];
                x = static_cast<ATV::cuda::mixed_t>(x);
            }
#endif

    auto check_water = [&](BasisSet basis, const std::vector<double>& charge) {
        std::printf("H2O RHF/%s\n", basis_set_name(basis));
        RHF method{basis, 0, 1e-12, 200};
        return check(method, water, charge, {0, 0, 0}, 0);
    };
    bool ok = check_water(BasisSet::Pople631Gs,
                          {-0.7284015337, 0.3642007669, 0.3642007669});
    ok &= check_water(BasisSet::STO3G, {-0.253021726353163, 0.126510863176576,
                                        0.126510863176584});
    ok &= check_water(
        BasisSet::Pople631G,
        {-0.5815654066627296, 0.29078270333136624, 0.29078270333136846});
    ok &= check_water(
        BasisSet::Pople631pGs,
        {-0.8407657822038175, 0.4203828911019002, 0.42038289110189997});
    UHF radical{BasisSet::STO3G, 5, 4, 0, 1e-12, 200};
    std::puts("OH UHF/STO-3G");
    ok &= check(radical, oh, {-0.109597147226992, 0.109597147227004},
                {1.055914870209955, -0.055914870209957}, 1);
    return ok ? 0 : 1;
}
