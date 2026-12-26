// Standalone public API replay. Run beside the PySCF 2.15.1 data files.
#include "esp_samples.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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
using Values = std::vector<double>;
struct Fit {
    Values q, v, residual;
};

enum class Policy { Strict, MolecularPotential, MolecularResidualOrParity };

bool compare(const char* label, const Values& values, const Values& reference,
             Policy policy = Policy::Strict) {
    if (values.size() != reference.size() || values.empty())
        return false;
    // The absolute floor is 1e-9 times the crossover in Hartree/e.
    double crossover = 0.;
    if (policy == Policy::MolecularPotential)
        crossover = 1.;
    else if (policy == Policy::MolecularResidualOrParity)
        crossover = 1e-3;
    double worst = 0, zero = 0;
    size_t index = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i]) || !std::isfinite(reference[i]))
            return false;
        const double delta = std::abs(values[i] - reference[i]);
        if (policy == Policy::Strict && reference[i] == 0) {
            zero = std::max(zero, delta);
            continue;
        }
        const double scaled =
            delta / std::max(crossover, std::abs(reference[i]));
        if (scaled > worst) {
            worst = scaled;
            index = i;
        }
    }
    std::printf(" %s_%s=%.9g@%zu zero_abs=%.9g", label,
                policy == Policy::Strict ? "rel" : "scaled", worst, index,
                zero);
    return worst <= 1e-9 && zero <= 1e-12;
}

template <class Model>
bool replay(const Model& model, const char* name, std::size_t count,
            const std::array<double, 3>& expected, const cpu::Frame& frame,
            const cpu::scf::MeanFieldOutputs& outputs, bool tight) {
    const auto grid = model.grid(frame);
    const auto base =
        std::string("h2o_") + name + (tight ? "_tight" : "") + "_pyscf_2.15.1";
    std::ifstream input(base + ".dat"), errors(base + ".residual");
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

    Fit pin{Values(3), potential, Values(count)};
    if (!std::getline(errors, header))
        return false;
    const auto offset = header.find("q [e] ");
    if (offset == std::string::npos)
        return false;
    std::istringstream charges(header.substr(offset + 6));
    for (auto& q : pin.q)
        if (!(charges >> q))
            return false;
    for (auto& r : pin.residual)
        if (!(errors >> r))
            return false;
    if (!(errors >> std::ws).eof())
        return false;

    bool valid = true;
    enum class Path { Supplied, Molecular };
    auto check = [&](const char* path, Path kind, Values q,
                     const Fit* host = nullptr) {
        Fit fit{std::move(q), std::move(ATV::internal::esp_samples),
                Values(count)};
        if (fit.q.size() != 3 || fit.v.size() != count)
            throw std::runtime_error("missing fit or diagnostic samples");
        const bool molecular = kind == Path::Molecular;
        Values independent(count), wrong = fit.v;
        std::array<double, 3> gradient{};
        double squares = 0, peak = 0;
        for (size_t k = 0; k < count; ++k) {
            double predicted = 0;
            std::array<double, 3> row{};
            for (int a = 0; a < 3; ++a) {
                row[a] = 1
                         / (units::kAngstromInBohr
                            * std::hypot(grid[k][0] - frame.span(kAtom_x)[a],
                                         grid[k][1] - frame.span(kAtom_y)[a],
                                         grid[k][2] - frame.span(kAtom_z)[a]));
                predicted += row[a] * fit.q[a];
            }
            if (molecular)
                wrong[k] = 2 * (8 * row[0] + row[1] + row[2]) - fit.v[k];
            independent[k] = predicted - pin.v[k];
            const double r = fit.residual[k] = predicted - fit.v[k];
            squares += r * r;
            peak = std::max(peak, std::abs(r));
            for (int a = 0; a < 3; ++a)
                gradient[a] += row[a] * r;
        }
        const auto& x = fit.q;
        const double total = x[0] + x[1] + x[2];
        const double lambda = -(gradient[0] + gradient[1] + gradient[2]) / 3;
        double defect = 0;
        for (double g : gradient)
            defect = std::max(defect, std::abs(g + lambda));
        std::printf("%s %s q=%.17g %.17g %.17g sum=%.9g rms=%.9g max=%.9g "
                    "stationarity=%.9g",
                    base.c_str(), path, x[0], x[1], x[2], total,
                    std::sqrt(squares / count), peak, defect);
        valid &= std::abs(total) <= 1e-10 && std::abs(x[1] - x[2]) <= 2e-3
                 && defect <= 1e-10;
        for (size_t a = 0; a < 3; ++a)
            valid &= std::abs(x[a] - expected[a]) <= 1e-3;
        valid &= compare("q", x, pin.q);
        const auto potential_policy =
            molecular ? Policy::MolecularPotential : Policy::Strict;
        const auto residual_policy =
            molecular ? Policy::MolecularResidualOrParity : Policy::Strict;
        valid &= compare("V", fit.v, pin.v, potential_policy);
        if (!molecular)
            wrong[count / 2] += 1e-6;
        valid &= !compare(molecular ? "reversed_sign" : "single_probe", wrong,
                          pin.v, potential_policy);
        valid &= compare("r", fit.residual, pin.residual, residual_policy);
        valid &=
            compare("pinned_r", independent, pin.residual, residual_policy);
        if (host) {
            valid &= compare("cpu_q", x, host->q);
            valid &= compare("cpu_V", fit.v, host->v, residual_policy);
            valid &=
                compare("cpu_r", fit.residual, host->residual, residual_policy);
        }
        std::puts("");
        return fit;
    };
    // RHF annotates the Frame with electronic units (eV/e).
    const auto e = units::PhysicalUnits::from_style("electronic");
    const auto hartree = units::Unit{e.energy().dimension,
                                     units::kHartreeInEv * e.energy().scale, 0};
    const auto supplied = model.fit_potential(potential, grid, frame, 0.0,
                                              hartree / e.charge(), e.length());
    const auto cpu_supplied = check("fit_potential", Path::Supplied, supplied);
    Fit reference;
    if (tight)
        reference = check("fit", Path::Molecular, model.fit(outputs, frame));
#ifdef ATV_HAS_CUDA
    using Device =
        std::conditional_t<std::is_same_v<Model, cpu::MKCharges>,
                           ATV::cuda::MKCharges, ATV::cuda::ChelpgCharges>;
    const Device device;
    if (device.grid(frame) != grid)
        return false;
    check("cuda_fit_potential", Path::Supplied,
          device.fit_potential(potential, grid, frame, 0., hartree / e.charge(),
                               e.length()),
          &cpu_supplied);
    if (tight) {
        ATV::cuda::scf::RHF rhf{cpu::scf::BasisSet::Pople631Gs, 0, 1e-12, 200};
        check("cuda_fit", Path::Molecular, device.fit(rhf, frame), &reference);
        valid &= rhf.converged() && std::isfinite(rhf.energy());
    }
#endif
    return valid;
}
} // namespace

int main() {
    constexpr auto policy = Policy::MolecularResidualOrParity;
    if (!compare("below_floor", {1e-6 + 9e-13}, {1e-6}, policy)
        || compare("above_floor", {1e-6 + 1.1e-12}, {1e-6}, policy)
        || !compare("relative_pass", {-2e-3 + 1.9e-12}, {-2e-3}, policy)
        || compare("relative_fail", {-2e-3 + 2.1e-12}, {-2e-3}, policy)
        || compare("supplied", {1e-6 + 9e-13}, {1e-6})
        || !compare("zero", {1e-12}, {0.})
        || compare("above_zero", {1.1e-12}, {0.}))
        return 1;
    std::puts("");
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
    bool valid = true;
    for (bool tight : {false, true}) {
        const bool mk = replay(
            cpu::MKCharges{}, "mk", 364,
            {-0.8070921420826791, 0.40400813835520338, 0.40308400372747571},
            frame, outputs, tight);
        const bool chelpg = replay(
            cpu::ChelpgCharges{}, "chelpg", 8485,
            {-0.80500612385678549, 0.40200885942968734, 0.40299726442709821},
            frame, outputs, tight);
        valid &= mk && chelpg;
    }
    return valid ? 0 : 1;
}
