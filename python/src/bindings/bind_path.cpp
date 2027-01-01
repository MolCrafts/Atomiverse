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
#include <optional>
#include <span>
#include <unordered_set>
#include <utility>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/growing_string.h"
#include "atomiverse/cpu/path/internal/image_forces.h"
#include "atomiverse/cpu/path/irc.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/path/string_method.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/replica/internal/band_rows.h"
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
            for (std::size_t j = 0; j < std::size(kEnergyAccumulators); ++j)
                energies_[i][j] = band.frame(i).meta.get(*kEnergyAccumulators[j]);
            stresses_[i] = band.frame(i).meta.get(kStress);
            if (!std::isfinite(band.frame(i).meta.get(kEnergy)) || !std::isfinite(optimizer_.image_max_force_[i]))
                throw std::runtime_error("NEB: nonfinite energy or force");
        }
    }

    void write(int image, Frame& f) const
    {
        for (std::size_t j = 0; j < std::size(kEnergyAccumulators); ++j)
            f.meta.get(*kEnergyAccumulators[j]) = energies_[image][j];
        f.meta.get(kStress) = stresses_[image];
        const auto& rows = optimizer_.rows_;
        rows.clear_reactions(f);
        for (int d = 0; d < 3; ++d)
        {
            auto x = f.span(internal::kPosition[d]);
            auto force = f.span(internal::kForce[d]);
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
    std::vector<std::array<double, std::size(kEnergyAccumulators)>> energies_;
    std::vector<MetaF64x6> stresses_;
};
} // namespace ATV::cpu::path

namespace
{
cpu::Frame endpoint(const nb::object& obj)
{
    auto ref = borrow_molpy_frame(obj);
    if (!has_molpy_column(*ref, "atoms", "tag"))
        throw std::invalid_argument("NEB requires atoms.tag");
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
    if (!f.meta.get(kBondPerAtom))
        return rows;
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

// Inspect the mounted components, including borrowed bond styles, before
// any of them reads topology. Only bonds are aligned by tag at the boundary.
class ImagePass final : public cpu::path::internal::StaticForces
{
  public:
    void check_topology(bool has_bonds) const
    {
        for_each_pending([has_bonds](const cpu::Component& c) {
            using Term = ATV::md::RespaTerm;
            const auto term = c.respa_term();
            if (term == Term::bond && !has_bonds)
                throw std::invalid_argument("NEB: supply bonds on both endpoints for a bond evaluator");
            if (term == Term::angle || term == Term::dihedral || term == Term::improper)
                throw std::invalid_argument("NEB supports bond topology only");
        });
    }
};

struct NebImage : python::PathHandle<ImagePass>
{
    bool shared = true;

    // A parameter object constructs a fresh term on each image. Reject a
    // list of parameters before a later invalid row can leave a partial band.
    template <class Params, class Evaluator>
    void set_categorical(const char* setter, const Params& p, Evaluator term)
    {
        if (!shared)
            throw nb::type_error("NEB: supply a single parameter object for the whole band");
        if constexpr (std::is_same_v<Params, cpu::task::BondHarmonicParams>)
        {
            // BondHarmonic checks raw type indices when resolving the bonds.
            const auto finite = [](double value) { return std::isfinite(value); };
            if (!std::ranges::all_of(p.K, finite) || !std::ranges::all_of(p.r0, finite))
                throw std::invalid_argument("NEB requires finite K and r0 for each bond type");
        }
        PathHandle::set_categorical(setter, p, std::move(term));
    }

    template <class Evaluator>
    void set_unmirrored_evaluator(Evaluator term, const char* name, bool local)
    {
        if (!shared)
            throw nb::type_error("NEB: supply a single parameter object for the whole band");
        PathHandle::set_unmirrored_evaluator(std::move(term), name, local);
    }

    template <class Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* name)
    {
#ifdef ATV_HAS_CLASS2
        if (const auto* bond = dynamic_cast<const cpu::BondClass2*>(&evaluator))
        {
            method.set_evaluator(cpu::BondClass2(bond->rows()));
            return;
        }
#endif
        if (shared)
            throw std::invalid_argument("NEB: supply a list of distinct mutable evaluators, one per image");
        PathHandle::set_local_evaluator(evaluator, name);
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
    std::vector<nb::object> slots;
    bool running = false;
    std::vector<nb::callable> continuous_functions;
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
        slots.reserve(count);
        for (int i = 0; i < count; ++i)
            slots.push_back(nb::cast(std::make_unique<NebImage>()));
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

    void require_idle() const
    {
        if (running)
            throw std::runtime_error("NEB is already running");
    }

    int traverse(visitproc visit, void* arg) const
    {
        for (const auto& slot : slots)
            Py_VISIT(slot.ptr());
        for (const auto& function : continuous_functions)
            Py_VISIT(function.ptr());
        Py_VISIT(images.ptr());
        return 0;
    }

    void clear()
    {
        continuous_functions.clear();
        slots.clear();
        images.reset();
    }

    void set_neighbor(const nb::object& value)
    {
        require_idle();
        for (auto& slot : slots)
            slot.attr("set_neighbor")(value);
    }

    void set_evaluator(const nb::object& value, bool continuous)
    {
        require_idle();
        if (continuous)
        {
            if (!nb::isinstance<nb::callable>(value))
                throw nb::type_error("NEB: continuous=True requires a single callable");
            continuous_functions.push_back(nb::borrow<nb::callable>(value));
            return;
        }
        const bool list = nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value);
        if (list)
        {
            if (nb::len(value) != slots.size())
                throw std::invalid_argument("NEB: supply one evaluator per image");
            std::unordered_set<PyObject*> seen;
            for (int i = 0; i < count; ++i)
            {
                if (!value[i].type().is(value[0].type()))
                    throw nb::type_error("NEB: use one evaluator type throughout the band");
                if (!seen.insert(value[i].ptr()).second)
                    throw std::invalid_argument("NEB: supply distinct evaluators in a list");
            }
        }
        for (int i = 0; i < count; ++i)
        {
            auto& slot = slots[i];
            nb::cast<NebImage&>(slot).shared = !list;
            const nb::object term = list ? nb::object(value[i]) : value;
            slot.attr("set_evaluator")(term);
        }
    }

    BigInt run(const nb::object& start, BigInt budget)
    {
        require_idle();
        NebImage::Running guard(running);
        const auto& first = nb::cast<NebImage&>(slots.front()).method;
        const bool image_terms = first.provides_force();
        if ((!image_terms && continuous_functions.empty()) || budget < 1)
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

        auto prototype = start.attr("copy")();
        std::vector<cpu::path::internal::StaticForces*> passes;
        passes.reserve(count);
        for (auto& slot : slots)
        {
            auto& image = nb::cast<NebImage&>(slot);
            image.method.check_topology(!topology.empty());
            image.prototype = prototype;
            image.method.set_units(style);
            passes.push_back(&image.method);
        }
        if (first.has_neighbor_list() && initial.has("atoms", "fixed"))
            cpu::internal::BandRows{}.build(initial, aligned.back(), true);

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
        cpu::path::internal::ImageForces forces(passes);
        cpu::PathDriver driver;
        driver.set_units(style);
        // ImageForces publishes the physical sums from private working Frames.
        // Add continuous terms on the original replica before NEB projection.
        if (image_terms)
        {
            driver.on(Phase::force).add_ref(forces, -1);
        }
        else
        {
            driver.on(Phase::force).add(cpu::ZeroStress{}, -998);
        }
        for (const auto& function : continuous_functions)
            driver.on(Phase::force).add(python::PythonEvaluator{function, prototype});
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
            // Each pass retains the physical state at its last evaluated geometry,
            // including the endpoints whose projected forces vanish.
            if (image_terms)
                passes[i]->write_charges(initial);
            output.append(nb::cast<NebImage&>(slots[i]).export_frame(initial));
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
#ifdef ATV_HAS_CUDA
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

    nb::class_<NebImage> image_slots(m, "_NebImage", nb::type_slots(python::path_gc_slots<NebImage>()));
    python::bind_path_evaluators(image_slots);
    nb::class_<NEB>(m, "NEB", nb::type_slots(python::path_gc_slots<NEB>()),
                    "Cartesian nudged elastic band with fixed endpoints. Supply either n_images "
                    "including endpoints for linear interpolation or a nonempty sequence of "
                    "interior_images in path order. The constructor snapshots these Frames and "
                    "final_frame. All images need matching tags, identities, cells, units and "
                    "matching bonds if present. Choose periodic images before construction. "
                    "Match int32 atoms.fixed by tag (0 mobile, 1 fixed) and supply identical "
                    "fixed positions. Only mobile atoms enter the tangent, springs and force threshold. "
                    "spring_k is energy/length², ftol energy/length and max_step length.")
        .def(nb::init<nb::object, int, double, bool, int, double, double, int>(), nb::arg("final_frame"),
             nb::arg("n_images"), nb::arg("spring_k"), nb::arg("climbing") = true, nb::arg("climb_after") = 5,
             nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05, nb::arg("memory") = 8)
        .def(nb::init<nb::object, nb::sequence, double, bool, int, double, double, int>(), nb::arg("final_frame"),
             nb::arg("interior_images"), nb::arg("spring_k"), nb::arg("climbing") = true, nb::arg("climb_after") = 5,
             nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05, nb::arg("memory") = 8)
        .def("set_evaluator", &NEB::set_evaluator, nb::arg("evaluator"), nb::kw_only(), nb::arg("continuous") = false,
             "Append one term. Pass a parameter object such as LJCut once for the whole band. "
             "Share one callable or pass a list or tuple of distinct callables of one type in "
             "image order, including both endpoints. Mutable native methods require the latter form. "
             "A callable writes meta['energy'] and atoms fx, fy, fz on a private Frame. Neighbor-list "
             "rebuilds wrap its positions while ix, iy, iz retain their initial values. "
             "Use continuous=True for a shared callback that needs the original band coordinates. "
             "It runs after the image terms and may also add a six-component meta['stress'].")
        .def("set_neighbor", &NEB::set_neighbor, nb::arg("comp"),
             "Install one neighbor list per image covering all pair cutoffs.")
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
