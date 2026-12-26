#include "../harness/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/gasteiger.cuh"
#include <numeric>

namespace {
using namespace ATV;
using namespace atv_perf;

template <class Driver, class Method>
void fluorinated_alkane(Session& s) {
    const int carbons = s.size(16666);
    const int n = 3 * carbons + 2;
    cpu::Frame frame(n);
    using Gas = cpu::semiempirical::GasteigerCharges;
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = Gas::type_id(i < carbons  ? "c3"
                                                 : i == n - 1 ? "f"
                                                              : "h");
    }
    frame.rebuild_tag_index(0, n);
    std::vector<int> valence(carbons + 1, 4);
    const bool branched = s.variant() == "branched";
    for (int i = 2; i <= carbons; ++i) {
        const int parent = branched ? i / 2 : i - 1;
        frame.add_bond(parent, i, 0);
        --valence[parent];
        --valence[i];
    }
    int terminal = carbons;
    for (int i = 1; i <= carbons; ++i)
        for (int j = 0; j < valence[i]; ++j)
            frame.add_bond(i, ++terminal, 0);

    const BigInt calls = s.steps(3);
    auto run = [&] {
        Driver driver;
        driver.set_evaluator(Method{});
        driver.build();
        driver.run(frame);
    };
    s.warmup(run);
    s.measure(calls, "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    const auto q = frame.span(kAtom_charge);
    s.check_invariant("net_charge",
                      std::accumulate(q.data(), q.data() + n, 0.0L), 1e-10, "e",
                      "neutral fluoroalkane");
}

ATV_PERF_CASE(s, {"semiempirical.gasteiger.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "PEOE on a fluoroalkane, size in carbons",
                  {"linear", "branched"},
                  0.03,
                  1e-5}) {
    fluorinated_alkane<cpu::Evaluate, cpu::semiempirical::GasteigerCharges>(s);
}
ATV_PERF_CASE(s, {"semiempirical.gasteiger.cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "PEOE on a fluoroalkane, size in carbons",
                  {"linear", "branched"},
                  0.03,
                  1e-5}) {
    fluorinated_alkane<ATV::cuda::Evaluate,
                       ATV::cuda::semiempirical::GasteigerCharges>(s);
}
} // namespace
