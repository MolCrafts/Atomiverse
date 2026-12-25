// Standalone public API replay. Run beside the PySCF 2.15.1 data files.
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/observe/esp_charges.h"
#include "atomiverse/cpu/scf/rhf.h"

#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <type_traits>
#endif

using namespace ATV;

namespace {
template <class Model>
bool replay(const Model& model, const char* name, std::size_t count,
            const std::array<double, 3>& expected, const cpu::Frame& frame,
            const cpu::scf::MeanFieldOutputs& outputs) {
    const auto grid = model.grid(frame);
    std::ifstream input(std::string("h2o_") + name + "_pyscf_2.15.1.dat");
    std::string header;
    if (grid.size() != count || !std::getline(input, header))
        return false;
    std::vector<double> potential(count);
    for (std::size_t k = 0; k < count; ++k) {
        for (double coordinate : grid[k]) {
            double pinned;
            if (!(input >> pinned) || !(std::abs(pinned - coordinate) <= 1e-12))
                return false;
        }
        if (!(input >> potential[k]) || !std::isfinite(potential[k]))
            return false;
    }
    if (!(input >> std::ws).eof())
        return false;

    auto check = [&](const char* path, const std::vector<double>& q) {
        if (q.size() != expected.size())
            return false;
        std::printf("%s %zu %s [e] %.17g %.17g %.17g\n", name, count, path,
                    q[0], q[1], q[2]);
        for (std::size_t a = 0; a < q.size(); ++a)
            if (!std::isfinite(q[a]) || std::abs(q[a] - expected[a]) > 1e-3)
                return false;
        return std::abs(q[0] + q[1] + q[2]) <= 1e-10
               && std::abs(q[1] - q[2]) <= 2e-3;
    };
    // RHF annotates the Frame with electronic units (eV/e).
    const auto e = units::PhysicalUnits::from_style("electronic");
    const auto hartree = units::Unit{e.energy().dimension,
                                     units::kHartreeInEv * e.energy().scale, 0};
    const auto supplied = model.fit_potential(potential, grid, frame, 0.0,
                                              hartree / e.charge(), e.length());
    const bool external = check("fit_potential", supplied);
    const auto reference = model.fit(outputs, frame);
    bool valid = check("fit", reference) && external;
#ifdef ATV_HAS_CUDA
    using Device =
        std::conditional_t<std::is_same_v<Model, cpu::MKCharges>,
                           ATV::cuda::MKCharges, ATV::cuda::ChelpgCharges>;
    const Device device;
    if (device.grid(frame) != grid)
        return false;
    auto compare = [&](const char* path, const auto& q, const auto& cpu_q) {
        if (!check(path, q) || q.size() != cpu_q.size())
            return false;
        for (std::size_t i = 0; i < q.size(); ++i)
            if (!(std::abs(q[i] - cpu_q[i]) <= 1e-9 * std::abs(cpu_q[i])))
                return false;
        return true;
    };
    ATV::cuda::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs, 0, 1e-12, 200};
    valid &= compare("cuda_fit_potential",
                     device.fit_potential(potential, grid, frame, 0.,
                                          hartree / e.charge(), e.length()),
                     supplied);
    valid &= compare("cuda_fit", device.fit(rhf, frame), reference);
    valid &= rhf.converged() && std::isfinite(rhf.energy());
#endif
    return valid;
}
} // namespace

int main() {
    cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] = i == 0 ? 0 : (i == 1 ? 0.7572 : -0.7572);
        frame.span(kAtom_z)[i] = i == 0 ? 0.1173 : -0.4692;
    }
    frame.box = cpu::Box::cubic(20.0);
    cpu::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs, 0, 1e-12, 200};
    // Resolve the density more tightly than the default sqrt(energy tolerance).
    rhf.conv_tol_grad = 1e-11;
    rhf.run(frame);
    if (!rhf.converged() || !std::isfinite(rhf.energy()))
        return 1;
    const auto outputs = rhf.result_handle();
    const bool mk =
        replay(cpu::MKCharges{}, "mk", 364,
               {-0.8070921420826791, 0.40400813835520338, 0.40308400372747571},
               frame, outputs);
    const bool chelpg =
        replay(cpu::ChelpgCharges{}, "chelpg", 8485,
               {-0.80500612385678549, 0.40200885942968734, 0.40299726442709821},
               frame, outputs);
    return mk && chelpg ? 0 : 1;
}
