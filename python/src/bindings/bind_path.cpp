#include "bind_dimer.h"
#include "bind_eigenvector_following.h"
#include "bind_modules.h"
#include "frame_guards.h"
#include "mecp_handle.h"
#include "molpy_frame_bridge.h"
#include "path_evaluator.h"
#include "string_binding.h"
#include <type_traits>

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <utility>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/growing_string.h"
#include "atomiverse/cpu/path/irc.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/path/string_method.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/replica/internal/prescribed_band.h"
#include "atomiverse/cpu/vibration/hessian_result.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#endif
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;

namespace ATV::cpu::path
{

// The optimizer already packs the evaluated coordinates and negative projected
// forces before moving. Keep matching physical metadata for export.
class EvaluatedBand final : public Component
{
  public:
    EvaluatedBand(const NebCoupling& coupling, const BandLBFGS& optimizer, int count)
        : coupling_(coupling), optimizer_(optimizer), energies_(count), stresses_(count)
    {
    }
    [[nodiscard]] std::string name() const override { return "evaluated_band"; }
    void launch(const LaunchContext& ctx) override
    {
        auto& band = *ctx.runtime.path.replicas;
        if (coupling_.undefined_tangent_)
            throw std::invalid_argument("NEB: undefined tangent; check image spacing and energies");
        if (coupling_.climbing_ && coupling_.climbing_image() < 0)
            band.set_converged(1, false);
        for (int i = 0; i < band.size(); ++i)
        {
            energies_[i] = band.frame(i).meta.get(kEnergy);
            stresses_[i] = band.frame(i).meta.get(kStress);
            if (!std::isfinite(energies_[i]) || !std::isfinite(optimizer_.image_max_force_[i]))
                throw std::runtime_error("NEB: nonfinite energy or force");
        }
    }

    void write(int image, Frame& f) const
    {
        f.meta.get(kEnergy) = energies_[image];
        f.meta.get(kEnergyBond) = energies_[image];
        f.meta.get(kStress) = stresses_[image];
        const auto& rows = optimizer_.rows_;
        rows.clear_reactions(f);
        constexpr std::array positions{kAtom_x, kAtom_y, kAtom_z};
        constexpr std::array forces{kAtom_fx, kAtom_fy, kAtom_fz};
        for (int d = 0; d < 3; ++d)
        {
            auto x = f.span(positions[d]);
            auto force = f.span(forces[d]);
            for (int m = 0; m < rows.size(); ++m)
            {
                const int i = rows[m];
                const int j = (image * rows.size() + m) * 3 + d;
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

namespace
{
cpu::Frame endpoint(const nb::object& obj)
{
    auto ref = borrow_molpy_frame(obj);
    if (!has_molpy_column(*ref, "atoms", "tag") || !molrs::frame_has_block(*ref, "bonds") ||
        !molrs::frame_block_n_rows(*ref, "bonds"))
        throw std::invalid_argument("NEB requires atoms.tag and bonds");
    for (const auto* block : {"angles", "dihedrals", "impropers"})
    {
        if (molrs::frame_has_block(*ref, block) && molrs::frame_block_n_rows(*ref, block))
            throw std::invalid_argument("NEB supports bond topology only");
    }
    auto f = cpu::internal::materialize(*ref, cpu::internal::EmptyHost::reject, {}, std::nullopt, {},
                                        cpu::internal::FixedAtoms::import_mask);
    if (f.nlocal() == 0)
        throw std::invalid_argument("NEB requires nonempty images");
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto values = std::as_const(f).span(key);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            if (!std::isfinite(values[i]))
                throw std::invalid_argument("NEB requires finite coordinates");
        }
    }
    return f;
}

auto bonds(const cpu::Frame& f)
{
    std::vector<std::array<TagInt, 3>> rows;
    const auto counts = f.span(kAtom_num_bond);
    const auto tags = f.span(kAtom_tag);
    const auto partners = f.span(kAtom_bond_atom);
    const auto types = f.span(kAtom_bond_type);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        for (int j = 0; j < counts[i]; ++j)
        {
            const TagInt a = tags[i];
            const TagInt b = partners(i, j);
            rows.push_back({std::min(a, b), std::max(a, b), types(i, j)});
        }
    }
    std::ranges::sort(rows);
    return rows;
}

struct PythonIrc : python::PathHandle<cpu::path::Irc>
{
    using PathHandle::PathHandle;

    const cpu::path::Irc& idle() const
    {
        require_idle();
        return method;
    }

    template <class Mode>
    void run(const nb::object& saddle, const Mode& mode)
    {
        require_idle();
        auto copy = saddle.attr("copy")();
        auto frame = cpu::internal::materialize(*borrow_molpy_frame(copy), cpu::internal::EmptyHost::reject, {},
                                                std::nullopt, {}, cpu::internal::FixedAtoms::import_mask);
        method.set_units(units::frame_profile(frame));
        // The evaluator and a failed run leave the last result's input alone.
        std::swap(prototype, copy);
        try
        {
            Running guard(running);
            nb::gil_scoped_release release;
            method.run(frame, mode);
        }
        catch (...)
        {
            std::swap(prototype, copy);
            throw;
        }
    }

    nb::object image(BigInt i, bool forward) const
    {
        cpu::Frame f;
        if (forward)
        {
            idle().forward_image(i, f);
        }
        else
        {
            idle().backward_image(i, f);
        }
        return export_frame(f);
    }
};

struct NEB
{
    std::vector<cpu::Frame> tail;
    int count;
    double spring;
    bool climb;
    int warmup;
    double ftol;
    double max_step;
    int memory;
    nb::object evaluator;
    BigInt iterations = 0;
    bool converged = false;
    int climbing_image = -1;
    nb::tuple images;

    NEB(const nb::object& end, int n, double k, bool climbing, int after, double tol, double step, int m,
        const nb::sequence& interior = {})
        : count(n), spring(k), climb(climbing), warmup(after), ftol(tol), max_step(step), memory(m)
    {
        auto final_image = endpoint(end);
        if (n < 3 || after < 0 || m < 1 || n > std::numeric_limits<int>::max() / 3 / final_image.nlocal())
        {
            throw std::invalid_argument("NEB requires n_images >= 3 within band capacity, climb_after "
                                        ">= 0 and memory >= 1");
        }
        for (double v : {k, tol, step})
        {
            if (!std::isfinite(v) || v <= 0)
                throw std::invalid_argument("spring_k, ftol and max_step must be finite and positive");
        }
        if (interior.is_valid())
        {
            tail.reserve(count - 1);
            for (int i = 0; i < count - 2; ++i)
                tail.push_back(endpoint(interior[i]));
        }
        tail.push_back(std::move(final_image));
    }

    NEB(const nb::object& end, const nb::sequence& interior, double k, bool climbing, int after, double tol,
        double step, int m)
        : NEB(end, image_count(interior), k, climbing, after, tol, step, m, interior)
    {
    }

    static int image_count(const nb::sequence& interior)
    {
        const auto size = nb::len(interior);
        if (size == 0 || size > std::numeric_limits<int>::max() - 2)
            throw std::invalid_argument("NEB requires nonempty interior_images within band capacity");
        return static_cast<int>(size) + 2;
    }

    void set_evaluator(nb::object value)
    {
        if (!nb::isinstance<cpu::task::BondHarmonicParams>(value)
#ifdef ATV_HAS_CLASS2
            && !nb::isinstance<cpu::BondClass2>(value)
#endif
        )
            throw nb::type_error("NEB requires BondHarmonic or BondClass2");
        evaluator = std::move(value);
    }

    BigInt run(const nb::object& start, BigInt budget)
    {
        if (!evaluator || budget < 1)
            throw std::invalid_argument("NEB requires set_evaluator and max_iter >= 1");
        auto initial = endpoint(start);
        // Import already checked tag uniqueness. Only permute private copies
        // if this run uses a different order from the constructor snapshots.
        const auto* tags = initial.span(kAtom_tag).data();
        const int n = initial.nlocal();
        std::span<const cpu::Frame> aligned = tail;
        std::vector<cpu::Frame> reordered;
        if (!std::ranges::all_of(tail, [&](const cpu::Frame& image) {
                return image.nlocal() == n && std::equal(tags, tags + n, image.span(kAtom_tag).data());
            }))
        {
            reordered = tail;
            for (std::size_t i = 0; i < reordered.size(); ++i)
            {
                auto& image = reordered[i];
                if (!image.restore_import_order(tags, n))
                    throw std::invalid_argument("NEB images need matching atom counts and unique tags");
                // restore_import_order only permutes migrating columns. Gather
                // the fixed mask from the original snapshot by its validated tags.
                const auto& source = tail[i];
                if (source.has("atoms", "fixed"))
                {
                    const auto& index = source.meta.get(cpu::kTagIndex);
                    const auto flags = source.span(minimizer::kAtomFixed);
                    auto sorted = image.span(minimizer::kAtomFixed);
                    for (int j = 0; j < n; ++j)
                        sorted[j] = flags[index.at(tags[j])];
                }
            }
            aligned = reordered;
        }
        const auto topology = bonds(initial);
        const auto style = units::frame_profile(initial);
        for (std::size_t i = 0; i < aligned.size(); ++i)
        {
            const auto& image = aligned[i];
            const auto label = "NEB image " + std::to_string(i + 1);
            python::check_endpoints(initial, image, label);
            if (initial.box.periodic() != image.box.periodic())
                throw std::invalid_argument(label + " periodicity differs");
            if (topology != bonds(image))
                throw std::invalid_argument(label + " bonds differ");
        }

        using path::Phase;
        std::unique_ptr<cpu::ReplicaExpansion> expansion;
        if (aligned.size() == 1)
        {
            expansion = std::make_unique<cpu::LinearInterpolation>(aligned.front(), count);
        }
        else
        {
            expansion = std::make_unique<cpu::internal::PrescribedBand>(initial, aligned);
        }
        cpu::path::NebCoupling coupling(spring, climb, warmup);
        cpu::path::BandLBFGS optimizer(memory, max_step, ftol);
        cpu::path::EvaluatedBand result(coupling, optimizer, count);
        cpu::PathDriver driver;
        driver.set_units(style);
        driver.on(Phase::force).add(cpu::ZeroStress{}, -998);
#ifdef ATV_HAS_CLASS2
        if (nb::isinstance<cpu::BondClass2>(evaluator))
        {
            driver.on(Phase::force).add(cpu::BondClass2(nb::cast<const cpu::BondClass2&>(evaluator).rows()));
        }
        else
#endif
        {
            const auto& p = nb::cast<const cpu::task::BondHarmonicParams&>(evaluator);
            for (const auto& bond : topology)
            {
                const auto type = static_cast<std::size_t>(bond[2]);
                if (type >= p.K.size() || type >= p.r0.size() || !std::isfinite(p.K[type]) ||
                    !std::isfinite(p.r0[type]))
                    throw std::invalid_argument("NEB requires finite K and r0 for each bond type");
            }
            driver.on(Phase::force).add(cpu::BondHarmonic{p.K, p.r0});
        }
        driver.on(Phase::couple).add_ref(coupling);
        driver.on(Phase::search_direction).add_ref(optimizer);
        driver.on(Phase::convergence_check).add_ref(optimizer).add_ref(result, 1);
        BigInt steps = 0;
        {
            nb::gil_scoped_release release;
            driver.build();
            steps = driver.run(initial, *expansion, budget);
        }
        nb::list output;
        for (int i = 0; i < count; ++i)
        {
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

void bind_path(nb::module_& m)
{
    ATV::python::bind_mecp(m);
    ATV::python::bind_dimer(m);
    ATV::python::bind_eigenvector_following(m);
    auto string = python::bind_string<cpu::path::StringMethod>(m, "StringMethod");
    python::bind_path_evaluators(string);
    auto growing = python::bind_string<cpu::path::GrowingString>(m, "GrowingString");
    python::bind_path_evaluators(growing);
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_cuda_string(m);
#endif
    nb::class_<PythonIrc> irc(m, "Irc", nb::type_slots(python::path_gc_slots<PythonIrc>()),
                              "Intrinsic reaction coordinate of all atoms: steepest descent in "
                              "mass-weighted coordinates (Gonzalez and Schlegel 1989) to both sides "
                              "of a saddle. step and kick are in length*mass**0.5, f_tol is the "
                              "largest atomic force at which a branch ends.");
    python::bind_path_evaluators(irc);
    irc.def(nb::init<double, BigInt, double, double>(), nb::arg("step") = 0.01, nb::arg("max_steps") = 500,
            nb::arg("f_tol") = 0.001, nb::arg("kick") = 0.05)
        .def(
            "run",
            [](PythonIrc& s, const nb::object& saddle,
               const nb::ndarray<nb::ro, double, nb::c_contig, nb::device::cpu>& mode) {
                s.run(saddle, std::span<const double>(mode.data(), mode.size()));
            },
            nb::arg("saddle"), nb::arg("mode"),
            "Follow both signs of a mass-weighted mode, such as the first "
            "column of HessianResult.normal_modes (3N values, xyz of each atom "
            "in turn). The saddle is not changed. Raises ValueError if the "
            "energy rises along the mode.")
#ifdef ATV_HAS_VIB
        .def(
            "run",
            [](PythonIrc& s, const nb::object& saddle, const cpu::vib::HessianResult& hessian) {
                s.run(saddle, hessian);
            },
            nb::arg("saddle"), nb::arg("hessian"), "Follow the one imaginary mode of a HessianResult.")
#endif
        .def_prop_ro(
            "saddle_energy", [](const PythonIrc& s) { return s.idle().saddle_energy(); }, "Energy of the saddle point.")
        .def_prop_ro(
            "forward_coordinates",
            [](const PythonIrc& s) { return nb::tuple(nb::cast(s.idle().forward_coordinates())); },
            "Path length from the saddle at each image, length*mass**0.5.")
        .def_prop_ro(
            "backward_coordinates",
            [](const PythonIrc& s) { return nb::tuple(nb::cast(s.idle().backward_coordinates())); },
            "Path length from the saddle at each image, length*mass**0.5.")
        .def_prop_ro(
            "forward_energies", [](const PythonIrc& s) { return nb::tuple(nb::cast(s.idle().forward_energies())); },
            "Energy tuple starting at the kick.")
        .def_prop_ro(
            "forward_final_energy", [](const PythonIrc& s) { return s.idle().forward_final_energy(); },
            "Last evaluated energy.")
        .def_prop_ro(
            "forward_final_max_force", [](const PythonIrc& s) { return s.idle().forward_final_max_force(); },
            "Largest atomic force at the last accepted image.")
        .def_prop_ro(
            "forward_updates", [](const PythonIrc& s) { return s.idle().forward_updates(); },
            "Completed moves excluding the kick.")
        .def_prop_ro(
            "forward_converged", [](const PythonIrc& s) { return s.idle().forward_converged(); },
            "True if the force fell below f_tol, false at exhaustion.")
        .def(
            "forward_image", [](const PythonIrc& s, BigInt i) { return s.image(i, true); }, nb::arg("i"),
            "Copy evaluated Frame i, starting at zero.")
        .def_prop_ro(
            "backward_energies", [](const PythonIrc& s) { return nb::tuple(nb::cast(s.idle().backward_energies())); },
            "Energy tuple starting at the kick.")
        .def_prop_ro(
            "backward_final_energy", [](const PythonIrc& s) { return s.idle().backward_final_energy(); },
            "Last evaluated energy.")
        .def_prop_ro(
            "backward_final_max_force", [](const PythonIrc& s) { return s.idle().backward_final_max_force(); },
            "Largest atomic force at the last accepted image.")
        .def_prop_ro(
            "backward_updates", [](const PythonIrc& s) { return s.idle().backward_updates(); },
            "Completed moves excluding the kick.")
        .def_prop_ro(
            "backward_converged", [](const PythonIrc& s) { return s.idle().backward_converged(); },
            "True if the force fell below f_tol, false at exhaustion.")
        .def(
            "backward_image", [](const PythonIrc& s, BigInt i) { return s.image(i, false); }, nb::arg("i"),
            "Copy evaluated Frame i, starting at zero.");

    nb::class_<NEB>(m, "NEB",
                    "Cartesian nudged elastic band with fixed endpoints. Supply either n_images "
                    "including endpoints for linear interpolation or a nonempty sequence of "
                    "interior_images in path order. The constructor snapshots these Frames and "
                    "final_frame. All images need matching tags, identities, cells, units and "
                    "bond-only topology. Choose periodic images before construction. "
                    "Match int32 atoms.fixed by tag (0 mobile, 1 fixed) and supply identical "
                    "fixed positions. Only mobile atoms enter the tangent, springs and force threshold. "
                    "spring_k is energy/length², ftol energy/length and max_step length.")
        .def(nb::init<nb::object, int, double, bool, int, double, double, int>(), nb::arg("final_frame"),
             nb::arg("n_images"), nb::arg("spring_k"), nb::arg("climbing") = true, nb::arg("climb_after") = 5,
             nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05, nb::arg("memory") = 8)
        .def(nb::init<nb::object, nb::sequence, double, bool, int, double, double, int>(), nb::arg("final_frame"),
             nb::arg("interior_images"), nb::arg("spring_k"), nb::arg("climbing") = true, nb::arg("climb_after") = 5,
             nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05, nb::arg("memory") = 8)
        .def("set_evaluator", &NEB::set_evaluator, nb::arg("evaluator"), "Select a harmonic or Class2 bond evaluator.")
        .def("run", &NEB::run, nb::arg("initial_frame"), nb::arg("max_iter"),
             "Return iterations executed without modifying inputs. With max_iter=1, images "
             "contains the starting band in initial tag order before any displacement. "
             "Inspect converged before using the barrier.")
        .def_ro("iterations", &NEB::iterations)
        .def_ro("converged", &NEB::converged)
        .def_ro("climbing_image", &NEB::climbing_image,
                "Zero-based climbing index or -1 during warmup or ordinary NEB.")
        .def_ro("images", &NEB::images, "Last evaluated Frames with physical energy and projected forces.");
}
