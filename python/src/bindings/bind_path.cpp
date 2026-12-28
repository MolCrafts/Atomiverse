#include "bind_eigenvector_following.h"
#include "frame_guards.h"
#include "mecp_handle.h"
#include "molpy_frame_bridge.h"
#include <type_traits>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/irc.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/path/string_method.h"
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/path/string_method.cuh"
#endif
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

// Both paths compare identities after establishing row correspondence.
std::string_view check_endpoints(const cpu::Frame& initial,
                                 const cpu::Frame& end,
                                 const std::string& method) {
    const auto style = units::frame_profile(initial);
    if (style != units::frame_profile(end)
        || (style == "lj"
            && units::reduced_reference(initial)
                   != units::reduced_reference(end)))
        throw std::invalid_argument(method + " endpoint units differ");
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (initial.box.cell()(i, j) != end.box.cell()(i, j))
                throw std::invalid_argument(method + " endpoint boxes differ");
    auto check_identity = [&](auto key) {
        const bool present = initial.has("atoms", key.key);
        if (present != end.has("atoms", key.key)
            || (present
                && !std::equal(initial.span(key).data(),
                               initial.span(key).data() + initial.nlocal(),
                               end.span(key).data())))
            throw std::invalid_argument(method
                                        + " endpoint atom identities differ");
    };
    check_identity(kAtom_type);
    check_identity(kAtom_atomic_number);
    return style;
}

struct PythonIrc {
    cpu::path::Irc method;
    nb::object prototype;
    bool running = false;

    PythonIrc(double step, BigInt budget, double tolerance, double kick)
        : method(step, budget, tolerance, kick) {}

    const cpu::path::Irc& idle() const {
        if (running)
            throw std::runtime_error("Irc already running");
        return method;
    }

    void run(nb::object saddle, double mx, double my) {
        idle();
        running = true;
        struct Guard {
            bool& flag;
            ~Guard() { flag = false; }
        } guard{running};
        auto copy = saddle.attr("copy")();
        auto frame = cpu::from_molpy(*borrow_molpy_frame(copy));
        {
            nb::gil_scoped_release release;
            method.run(frame, mx, my);
        }
        prototype = std::move(copy);
    }

    nb::object image(BigInt i, bool forward) const {
        cpu::Frame f;
        if (forward)
            idle().forward_image(i, f);
        else
            idle().backward_image(i, f);
        auto copy = prototype.attr("copy")();
        cpu::to_molpy(f, *borrow_molpy_frame(copy));
        return copy;
    }
};

// Preserve input-only molpy fields when exporting native image snapshots.
template <class Method>
struct StringBinding {
    Method method;
    nb::object prototype;
    std::vector<double> coordinates;
    bool running = false;

    StringBinding(int count, double step, BigInt budget, double tolerance)
        : method(count, step, budget, tolerance) {}

    void require_idle() const {
        if (running)
            throw std::runtime_error("StringMethod already running");
    }

    void set_force_fn(nb::callable fn) {
        require_idle();
        method.set_force_fn([this, fn = std::move(fn)](cpu::Frame& image) {
            nb::gil_scoped_acquire acquire;
            auto copy = prototype.attr("copy")();
            auto ref = borrow_molpy_frame(copy);
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                std::copy_n(image.span(key).data(), image.nlocal(),
                            coordinates.begin());
                molrs::frame_set_column_f64(
                    *ref, key.block, key.key,
                    ::rust::Slice<const double>(coordinates.data(),
                                                coordinates.size()));
            }
            fn(copy);
            image.meta.get(kEnergy) =
                nb::cast<double>(copy.attr("meta")["energy"]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                auto values = molrs::frame_column_f64(*ref, key.block, key.key);
                if (values.size() != static_cast<size_t>(image.nlocal()))
                    throw std::invalid_argument(
                        "StringMethod requires forces fx, fy, fz");
                std::copy(values.begin(), values.end(), image.span(key).data());
            }
        });
    }

    BigInt run(nb::object start, nb::object end) {
        require_idle();
        auto a = cpu::from_molpy(*borrow_molpy_frame(start));
        auto b = cpu::from_molpy(*borrow_molpy_frame(end));
        if (a.nlocal() != b.nlocal()
            || !std::equal(a.span(kAtom_tag).data(),
                           a.span(kAtom_tag).data() + a.nlocal(),
                           b.span(kAtom_tag).data()))
            throw std::invalid_argument(
                "StringMethod needs matching atom rows and tags");
        check_endpoints(a, b, "StringMethod");
        // Every copy starts with missing outputs, even for evaluated endpoints.
        prototype = start.attr("copy")();
        const double missing = std::numeric_limits<double>::quiet_NaN();
        prototype.attr("meta")["energy"] = missing;
        coordinates.assign(a.nlocal(), missing);
        auto ref = borrow_molpy_frame(prototype);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            molrs::frame_set_column_f64(
                *ref, key.block, key.key,
                ::rust::Slice<const double>(coordinates.data(),
                                            coordinates.size()));
        running = true;
        struct Guard {
            bool& flag;
            ~Guard() { flag = false; }
        } guard{running};
        nb::gil_scoped_release release;
        return method.run(a, b);
    }
};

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
        const auto style = check_endpoints(initial, end, "NEB");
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

template <class Method>
static void bind_string(nb::module_& m, const char* name) {
    using PythonString = StringBinding<Method>;
    nb::class_<PythonString> cls(m, name,
                                 "Fixed-image Cartesian string. Step is "
                                 "length/force and f_tol is force.");
    cls.def(nb::init<int, double, BigInt, double>(), nb::arg("n_images") = 12,
            nb::arg("step") = 0.01, nb::arg("max_iter") = 200,
            nb::arg("f_tol") = 0.05)
        .def(
            "use_muller_brown",
            [](PythonString& s) {
                s.require_idle();
                s.method.use_muller_brown();
            },
            "Select the one-particle dimensionless Müller–Brown surface.")
        .def(
            "use_double_well",
            [](PythonString& s, double coupling) {
                s.require_idle();
                s.method.use_double_well(coupling);
            },
            nb::arg("coupling") = 0.0,
            "Sum (x*x-1)**2 + (y*y+z*z)/2 plus coupling*r**2/2 between "
            "adjacent rows in model units.")
        .def(
            "projected_force",
            [](const PythonString& s, int i) {
                s.require_idle();
                return s.method.projected_force(i);
            },
            nb::arg("i"),
            "Copy atom-major xyz forces normal to the string at interior "
            "image i before the last update.")
        .def("run", &PythonString::run, nb::arg("start_frame"),
             nb::arg("end_frame"),
             "Return completed updates between fixed endpoints with matching "
             "units, cells, atom rows, tags and optional types and species.")
        .def(
            "image",
            [](const PythonString& s, int i) {
                s.require_idle();
                cpu::Frame f;
                s.method.image(i, f);
                auto copy = s.prototype.attr("copy")();
                cpu::to_molpy(f, *borrow_molpy_frame(copy));
                return copy;
            },
            nb::arg("i"),
            "Copy a final Frame with physical energy and forces (zero-based).")
        .def(
            "energy",
            [](const PythonString& s, int i) {
                s.require_idle();
                return s.method.energy(i);
            },
            nb::arg("i"), "Final physical energy at image i.")
        .def(
            "max_energy",
            [](const PythonString& s) {
                s.require_idle();
                return s.method.max_energy();
            },
            "Largest final physical energy.")
        .def_prop_ro("converged",
                     [](const PythonString& s) {
                         s.require_idle();
                         return s.method.converged();
                     })
        .def_prop_ro("n_images",
                     [](const PythonString& s) { return s.method.n_images; });
    if constexpr (std::is_same_v<Method, cpu::path::StringMethod>)
        cls.def(
            "set_force_fn", &PythonString::set_force_fn, nb::arg("fn"),
            "Fill meta['energy'] and atoms fx, fy, fz on each supplied Frame "
            "snapshot.");
}
void bind_path(nb::module_& m) {
    bind_mecp(m);
    ATV::python::bind_eigenvector_following(m);
    bind_string<cpu::path::StringMethod>(m, "StringMethod");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_string<ATV::cuda::path::StringMethod>(m, "CudaStringMethod");
#endif
    nb::class_<PythonIrc>(m, "Irc",
                          "Unit-mass intrinsic reaction coordinate on the "
                          "dimensionless Müller–Brown surface. Backtracking "
                          "limits each accepted displacement to step.")
        .def(nb::init<double, BigInt, double, double>(), nb::arg("step") = 0.01,
             nb::arg("max_steps") = 500, nb::arg("f_tol") = 0.001,
             nb::arg("kick") = 0.05)
        .def(
            "use_muller_brown",
            [](PythonIrc& s) {
                s.idle();
                s.method.use_muller_brown();
            },
            "Select the one-particle analytic surface before running.")
        .def("run", &PythonIrc::run, nb::arg("saddle"), nb::arg("mode_x") = 0.0,
             nb::arg("mode_y") = 1.0,
             "Follow both signs of the normalized planar mode without changing "
             "saddle. Raises RuntimeError if either kick rounds away.")
        .def_prop_ro(
            "forward_energies",
            [](const PythonIrc& s) {
                return nb::tuple(nb::cast(s.idle().forward_energies()));
            },
            "Energy tuple starting at the kick.")
        .def_prop_ro(
            "forward_final_energy",
            [](const PythonIrc& s) { return s.idle().forward_final_energy(); },
            "Last evaluated energy.")
        .def_prop_ro(
            "forward_final_force_norm",
            [](const PythonIrc& s) {
                return s.idle().forward_final_force_norm();
            },
            "Force magnitude at the last accepted image.")
        .def_prop_ro(
            "forward_updates",
            [](const PythonIrc& s) { return s.idle().forward_updates(); },
            "Completed moves excluding the kick.")
        .def_prop_ro(
            "forward_converged",
            [](const PythonIrc& s) { return s.idle().forward_converged(); },
            "True if the force fell below f_tol, false at exhaustion.")
        .def(
            "forward_image",
            [](const PythonIrc& s, BigInt i) { return s.image(i, true); },
            nb::arg("i"), "Copy evaluated Frame i, starting at zero.")
        .def_prop_ro(
            "backward_energies",
            [](const PythonIrc& s) {
                return nb::tuple(nb::cast(s.idle().backward_energies()));
            },
            "Energy tuple starting at the kick.")
        .def_prop_ro(
            "backward_final_energy",
            [](const PythonIrc& s) { return s.idle().backward_final_energy(); },
            "Last evaluated energy.")
        .def_prop_ro(
            "backward_final_force_norm",
            [](const PythonIrc& s) {
                return s.idle().backward_final_force_norm();
            },
            "Force magnitude at the last accepted image.")
        .def_prop_ro(
            "backward_updates",
            [](const PythonIrc& s) { return s.idle().backward_updates(); },
            "Completed moves excluding the kick.")
        .def_prop_ro(
            "backward_converged",
            [](const PythonIrc& s) { return s.idle().backward_converged(); },
            "True if the force fell below f_tol, false at exhaustion.")
        .def(
            "backward_image",
            [](const PythonIrc& s, BigInt i) { return s.image(i, false); },
            nb::arg("i"), "Copy evaluated Frame i, starting at zero.");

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
