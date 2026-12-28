#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/xdm.h"
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/scf/xdm.cuh"
#endif
#include "water_chain.h"
#include <chrono>
#include <fstream>

namespace {
using namespace atv_perf;
using namespace ATV::cpu::scf;
/// Two free atoms, H then O: Z, volume, polarizability and the number of rows,
/// then the density spline as four coefficients a row.
std::vector<XDM::Reference> read_atoms(const std::string& path) {
    std::ifstream input(path);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<XDM::Reference> refs(2);
    for (auto& ref : refs) {
        int count;
        input >> ref.z >> ref.volume >> ref.alpha >> count;
        if (count != (ref.z == 1 ? 201 : 401))
            throw std::invalid_argument(
                "unexpected size of the density spline");
        ref.spline.resize(count);
        for (auto& row : ref.spline)
            for (double& v : row)
                input >> v;
    }
    return refs;
}
template <class Model>
void measure_xdm(Session& s) {
    const auto file = s.param("atoms", "");
    if (file.empty())
        throw UsageError("supply --param atoms=PATH, the free-atom densities "
                         "(format: read_atoms in xdm_cpu.cpp)");
    const int waters = s.size(4);
    if (waters < 1 || waters > 65535 / 7)
        throw UsageError("--size must be positive with at most 65535 AOs");
    auto frame = water_chain::make(waters);
    Model model(BasisSet::STO3G, 0.754, 1.102, read_atoms(file));
    const auto start = std::chrono::steady_clock::now();
    // Five occupied Löwdin orbitals per monomer avoid an O(K^4) ERI store.
    const ShellList shells(AtomList(frame), BasisSet::STO3G);
    auto c = ATV::cpu::linalg::build_orthogonalization_matrix(
        internal::IntegralWorkspace::overlap(shells));
    RealVector occ = xt::ones<double>({7 * waters});
    for (int i = 0; i < waters; ++i)
        occ(7 * i + 3) = occ(7 * i + 4) = 0;
    SlaterDeterminant det(std::move(c), xt::zeros<double>({7 * waters}),
                          std::move(occ), 5 * waters);
    s.metric(
        "orbital_preparation",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count(),
        "s");
    s.metric("nao", 7 * waters, "count");
    s.metric("occupied", 5 * waters, "count");
    s.metric("grid_points", 194 * 140 * waters, "count");
    double energy = 0;
    auto run = [&] { energy = model.calc_energy(frame, det); };
    s.warmup(run);
    s.measure(1, "call", run);
    if (!std::isfinite(energy) || energy >= 0)
        throw std::runtime_error("invalid XDM energy");
    double residual = 0;
    for (int k = 0; k < 3; ++k) {
        double sum = 0;
        for (const auto& f : model.forces())
            sum += f[k];
        residual = std::max(residual, std::abs(sum));
    }
    s.check_invariant("net_force", residual, 1e-12, "Ha/Bohr",
                      "equal and opposite pair forces");
}
ATV_PERF_CASE(s, {"scf.xdm-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular XDM on a Löwdin STO-3G water chain",
                  {"bj"},
                  0.03,
                  1e-4}) {
    measure_xdm<XDM>(s);
}
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
ATV_PERF_CASE(s, {"scf.xdm",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "Molecular XDM on a Löwdin STO-3G water chain",
                  {"bj"},
                  0.03,
                  1e-4}) {
    measure_xdm<ATV::cuda::scf::XDM>(s);
}
#endif
} // namespace
