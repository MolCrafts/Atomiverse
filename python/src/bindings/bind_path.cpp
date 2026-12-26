#include "frame_guards.h"
#include "molpy_frame_bridge.h"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#endif
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;

namespace ATV::cpu::path {

// The optimizer already packs the evaluated coordinates and negative projected
// forces before moving. Keep matching physical metadata for export.
class EvaluatedBand final : public Component {
  public:
    EvaluatedBand(const NebCoupling& coupling, const BandLBFGS& optimizer,
                  int count)
        : coupling_(coupling), optimizer_(optimizer), energies_(count),
          stresses_(count) {}
    std::string name() const override { return "evaluated_band"; }
    void launch(const LaunchContext& ctx) override {
        auto& band = *ctx.runtime.path.replicas;
        if (coupling_.undefined_tangent_)
            throw std::invalid_argument(
                "NEB: undefined tangent; check image spacing and energies");
        if (coupling_.climbing_ && coupling_.climbing_image() < 0)
            band.set_converged(1, false);
        for (int i = 0; i < band.size(); ++i) {
            energies_[i] = band.frame(i).meta.get(kEnergy);
            stresses_[i] = band.frame(i).meta.get(kStress);
            if (!std::isfinite(energies_[i])
                || !std::isfinite(optimizer_.image_max_force_[i]))
                throw std::runtime_error("NEB: nonfinite energy or force");
        }
    }

    void write(int image, Frame& f) const {
        f.meta.get(kEnergy) = energies_[image];
        f.meta.get(kEnergyBond) = energies_[image];
        f.meta.get(kStress) = stresses_[image];
        constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
        constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};
        for (int d = 0; d < 3; ++d) {
            auto x = f.span(positions[d]);
            auto force = f.span(forces[d]);
            for (int i = 0; i < f.nlocal(); ++i) {
                const int j = (image * f.nlocal() + i) * 3 + d;
                x[i] = optimizer_.x_[j];
                force[i] = -optimizer_.g_[j];
            }
        }
    }

  private:
    const NebCoupling& coupling_;
    const BandLBFGS& optimizer_;
    std::vector<double> energies_;
    std::vector<MetaF64x6> stresses_;
};
} // namespace ATV::cpu::path

namespace {
cpu::Frame endpoint(nb::object obj) {
    auto ref = borrow_molpy_frame(obj);
    if (!has_molpy_column(*ref, "atoms", "tag")
        || !molrs::frame_has_block(*ref, "bonds")
        || !molrs::frame_block_n_rows(*ref, "bonds"))
        throw std::invalid_argument("NEB requires atoms.tag and bonds");
    for (auto block : {"angles", "dihedrals", "impropers"})
        if (molrs::frame_has_block(*ref, block)
            && molrs::frame_block_n_rows(*ref, block))
            throw std::invalid_argument("NEB supports bond topology only");
    auto f = cpu::from_molpy(*ref);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        for (int i = 0; i < f.nlocal(); ++i)
            if (!std::isfinite(f.span(key)[i]))
                throw std::invalid_argument("NEB requires finite coordinates");
    return f;
}

auto bonds(const cpu::Frame& f) {
    std::vector<std::array<TagInt, 3>> rows;
    for (int i = 0; i < f.nlocal(); ++i)
        for (int j = 0; j < f.span(kAtom_num_bond)[i]; ++j) {
            const TagInt a = f.span(kAtom_tag)[i],
                         b = f.span(kAtom_bond_atom)(i, j);
            rows.push_back({std::min(a, b), std::max(a, b),
                            f.span(kAtom_bond_type)(i, j)});
        }
    std::sort(rows.begin(), rows.end());
    return rows;
}

struct NEB {
    cpu::Frame final;
    int count;
    double spring;
    bool climb;
    int warmup;
    double ftol;
    double max_step;
    int memory;
    nb::object evaluator;
    int iterations = 0;
    bool converged = false;
    int climbing_image = -1;
    nb::tuple images;

    NEB(nb::object end, int n, double k, bool climbing, int after, double tol,
        double step, int m)
        : final(endpoint(end)), count(n), spring(k), climb(climbing),
          warmup(after), ftol(tol), max_step(step), memory(m) {
        if (n < 3 || after < 0 || m < 1
            || n > std::numeric_limits<int>::max() / 3 / final.nlocal())
            throw std::invalid_argument(
                "NEB requires n_images >= 3 within band capacity, climb_after "
                ">= 0 and memory >= 1");
        for (double v : {k, tol, step})
            if (!std::isfinite(v) || v <= 0)
                throw std::invalid_argument(
                    "spring_k, ftol and max_step must be finite and positive");
    }

    void set_evaluator(nb::object value) {
        if (!nb::isinstance<cpu::task::BondHarmonicParams>(value)
#ifdef ATV_HAS_CLASS2
            && !nb::isinstance<cpu::BondClass2>(value)
#endif
        )
            throw nb::type_error("NEB requires BondHarmonic or BondClass2");
        evaluator = std::move(value);
    }

    int run(nb::object start, int budget) {
        if (!evaluator || budget < 1)
            throw std::invalid_argument(
                "NEB requires set_evaluator and max_iter >= 1");
        auto initial = endpoint(start);
        auto end = final;
        int n = initial.nlocal();
        if (!end.restore_import_order(initial.span(kAtom_tag).data(), n))
            throw std::invalid_argument(
                "NEB endpoints need matching unique tags");
        const auto style = units::frame_profile(initial);
        if (style != units::frame_profile(end)
            || (style == "lj"
                && units::reduced_reference(initial)
                       != units::reduced_reference(end)))
            throw std::invalid_argument("NEB endpoint units differ");
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (initial.box.cell()(i, j) != end.box.cell()(i, j))
                    throw std::invalid_argument("NEB endpoint boxes differ");
        auto check_identity = [&](auto key) {
            const bool present = initial.has("atoms", key.key);
            if (present != end.has("atoms", key.key)
                || (present
                    && !std::equal(initial.span(key).data(),
                                   initial.span(key).data() + n,
                                   end.span(key).data())))
                throw std::invalid_argument(
                    "NEB endpoint atom identities differ");
        };
        check_identity(kAtom_type);
        check_identity(kAtom_atomic_number);
        const auto topology = bonds(initial);
        if (topology != bonds(end))
            throw std::invalid_argument("NEB endpoint bonds differ");

        using path::Phase;
        cpu::LinearInterpolation expansion(std::move(end), count);
        cpu::path::NebCoupling coupling(spring, climb, warmup);
        cpu::path::BandLBFGS optimizer(memory, max_step, ftol);
        cpu::path::EvaluatedBand result(coupling, optimizer, count);
        cpu::PathDriver driver;
        driver.set_units(style);
        driver.on(Phase::force).add(cpu::ZeroStress{}, -998);
#ifdef ATV_HAS_CLASS2
        if (nb::isinstance<cpu::BondClass2>(evaluator))
            driver.on(Phase::force)
                .add(cpu::BondClass2(
                    nb::cast<const cpu::BondClass2&>(evaluator).rows()));
        else
#endif
        {
            const auto& p =
                nb::cast<const cpu::task::BondHarmonicParams&>(evaluator);
            for (const auto& bond : topology) {
                const auto type = static_cast<std::size_t>(bond[2]);
                if (type >= p.K.size() || type >= p.r0.size()
                    || !std::isfinite(p.K[type]) || !std::isfinite(p.r0[type]))
                    throw std::invalid_argument(
                        "NEB requires finite K and r0 for each bond type");
            }
            driver.on(Phase::force).add(cpu::BondHarmonic{p.K, p.r0});
        }
        driver.on(Phase::couple).add_ref(coupling);
        driver.on(Phase::search_direction).add_ref(optimizer);
        driver.on(Phase::convergence_check)
            .add_ref(optimizer)
            .add_ref(result, 1);
        int steps;
        {
            nb::gil_scoped_release release;
            driver.build();
            steps = driver.run(initial, expansion, budget);
        }
        nb::list output;
        for (int i = 0; i < count; ++i) {
            result.write(i, initial);
            auto image = start.attr("copy")();
            cpu::to_molpy(initial, *borrow_molpy_frame(image));
            output.append(image);
        }
        images = nb::tuple(output);
        iterations = steps;
        converged = driver.converged();
        climbing_image = coupling.climbing_image();
        return steps;
    }
};
} // namespace

void bind_path(nb::module_& m) {
    nb::class_<NEB>(m, "NEB",
                    "Cartesian nudged elastic band. Use matching tagged bond "
                    "Frames in one unit style. Spring is energy/length², ftol "
                    "energy/length and max_step length.")
        .def(
            nb::init<nb::object, int, double, bool, int, double, double, int>(),
            nb::arg("final_frame"), nb::arg("n_images"), nb::arg("spring_k"),
            nb::arg("climbing") = true, nb::arg("climb_after") = 5,
            nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05,
            nb::arg("memory") = 8)
        .def("set_evaluator", &NEB::set_evaluator, nb::arg("evaluator"),
             "Select a harmonic or Class2 bond evaluator.")
        .def("run", &NEB::run, nb::arg("initial_frame"), nb::arg("max_iter"),
             "Return iterations executed. Inspect converged before using the "
             "barrier.")
        .def_ro("iterations", &NEB::iterations)
        .def_ro("converged", &NEB::converged)
        .def_ro(
            "climbing_image", &NEB::climbing_image,
            "Zero-based climbing index or -1 during warmup or ordinary NEB.")
        .def_ro(
            "images", &NEB::images,
            "Last evaluated Frames with physical energy and projected forces.");
}
