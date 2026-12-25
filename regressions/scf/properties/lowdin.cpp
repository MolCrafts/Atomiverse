// Public RHF/UHF Löwdin replay. PySCF 2.15.1 pins and units in REFERENCE.md.
#include <cmath>
#include <cstdio>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/lowdin.h"
#include "atomiverse/cpu/scf/methods.h"

using namespace ATV;

namespace {
bool check(auto& method, cpu::Frame& frame, const std::vector<double>& charge,
           const std::vector<double>& spin, int unpaired) {
    method.run(frame);
    if (!method.converged())
        return false;
    const auto handle = method.result_handle();
    const auto q = cpu::lowdin_charge(handle, frame);
    const auto sigma = cpu::lowdin_spin(handle, frame);
    if (q.size() != charge.size() || sigma.size() != spin.size())
        return false;
    double sum_q = 0, sum_spin = 0;
    bool ok = true;
    for (std::size_t i = 0; i < q.size(); ++i) {
        std::printf("atom %zu q %.17g spin %.17g\n", i, q[i], sigma[i]);
        sum_q += q[i];
        sum_spin += sigma[i];
        ok &= std::abs(q[i] - charge[i]) <= 1e-6;
        ok &= unpaired ? std::abs(sigma[i] - spin[i]) <= 1e-6 : sigma[i] == 0;
    }
    std::printf("sum q %.17g spin %.17g\n", sum_q, sum_spin);
    return ok && std::abs(sum_q) <= 1e-10
           && std::abs(sum_spin - unpaired) <= 1e-10;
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

    RHF pople{BasisSet::Pople631Gs, 0, 1e-12, 200};
    RHF minimal{BasisSet::STO3G, 0, 1e-12, 200};
    UHF radical{BasisSet::STO3G, 5, 4, 0, 1e-12, 200};
    std::puts("H2O RHF/6-31G*");
    bool ok = check(pople, water, {-0.7284015337, 0.3642007669, 0.3642007669},
                    {0, 0, 0}, 0);
    std::puts("H2O RHF/STO-3G");
    ok &= check(minimal, water,
                {-0.253021726353163, 0.126510863176576, 0.126510863176584},
                {0, 0, 0}, 0);
    std::puts("OH UHF/STO-3G");
    ok &= check(radical, oh, {-0.109597147226992, 0.109597147227004},
                {1.055914870209955, -0.055914870209957}, 1);
    return ok ? 0 : 1;
}
