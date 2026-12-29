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
#include <utility>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/path/internal/static_forces.h"
#include "atomiverse/cpu/path/irc.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/path/string_method.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/replica/internal/band_rows.h"
#include "atomiverse/cpu/replica/internal/prescribed_band.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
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
            for (std::size_t j = 0; j < energies_[i].size(); ++j)
                energies_[i][j] = band.frame(i).meta.get(*kEnergyAccumulators[j]);
            stresses_[i] = band.frame(i).meta.get(kStress);
            if (!std::isfinite(band.frame(i).meta.get(kEnergy)) || !std::isfinite(optimizer_.image_max_force_[i]))
                throw std::runtime_error("NEB: nonfinite energy or force");
        }
    }

    void write(int image, Frame& f) const
    {
        for (std::size_t j = 0; j < energies_[image].size(); ++j)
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
    if (f.meta.get(kBondPerAtom) == 0)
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

using cpu::path::internal::StaticForces;

// Evaluate prepares periodic halos on its own work Frame. Copy the physical
// result back before callbacks add to it at the continuous band positions.
class NativeImageForces final : public cpu::Potential
{
  public:
    explicit NativeImageForces(StaticForces& pass) : pass_(pass) {}
    [[nodiscard]] std::string name() const override { return "native_image_forces"; }
    void launch(const cpu::LaunchContext& ctx) override { pass_.evaluate(ctx.frame, ctx.step); }

  private:
    StaticForces& pass_;
};

struct NEB
{
    python::PathHandle<StaticForces> evaluators;
    std::vector<cpu::Frame> tail;
    int count;
    double spring;
    bool climb;
    int warmup;
    double ftol;
    double max_step;
    int memory;
    bool needs_bonds = false;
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

    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(images.ptr());
        return evaluators.traverse(visit, arg);
    }

    void clear()
    {
        images.reset();
        evaluators.clear();
    }

    BigInt run(const nb::object& start, BigInt budget)
    {
        evaluators.require_idle();
        auto& method = evaluators.method;
        const bool native = method.has_force();
        if ((!native && evaluators.functions.empty()) || budget < 1)
            throw std::invalid_argument("NEB requires set_evaluator and max_iter >= 1");
        decltype(evaluators)::Running guard(evaluators.running);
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

        if (needs_bonds && topology.empty())
            throw std::invalid_argument("NEB bond evaluators require bonds on every image");
        if (method.has_neighbor_list() && initial.has("atoms", "fixed"))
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
        cpu::PathDriver driver;
        driver.set_units(style);
        driver.on(Phase::force).add(cpu::ZeroStress{}, -998);
        evaluators.prototype = start.attr("copy")();
        if (native)
        {
            method.set_units(style);
            driver.on(Phase::force).add(NativeImageForces{method}, -1);
        }
        for (const auto& function : evaluators.functions)
            driver.on(Phase::force).add(python::PythonEvaluator{function, evaluators.prototype});
        driver.on(Phase::couple).add_ref(coupling);
        driver.on(Phase::search_direction).add_ref(optimizer);
        driver.on(Phase::convergence_check).add_ref(optimizer).add_ref(result, 1);
        BigInt steps = 0;
        {
            nb::gil_scoped_release release;
            std::optional<StaticForces::Session> session;
            if (native)
                session.emplace(method, initial);
            driver.build();
            steps = driver.run(initial, *expansion, budget);
            if (session)
                session->close();
        }
        nb::list output;
        for (int i = 0; i < count; ++i)
        {
            result.write(i, initial);
            output.append(evaluators.export_frame(initial));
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
    ATV::python::bind_eigenvector_following(m);
    auto string = python::bind_string<cpu::path::StringMethod>(m, "StringMethod");
    python::bind_path_evaluators(string);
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

    nb::class_<NEB>(m, "NEB", nb::type_slots(python::path_gc_slots<NEB>()),
                    "Cartesian nudged elastic band with fixed endpoints. Supply either n_images "
                    "including endpoints for linear interpolation or a nonempty sequence of "
                    "interior_images in path order. The constructor snapshots these Frames and "
                    "final_frame. All images need matching tags, identities, cells, units and "
                    "optional bonds. Choose periodic images before construction. "
                    "Match int32 atoms.fixed by tag (0 mobile, 1 fixed) and supply identical "
                    "fixed positions. Only mobile atoms enter the tangent, springs and force threshold. "
                    "spring_k is energy/length², ftol energy/length and max_step length.")
        .def(nb::init<nb::object, int, double, bool, int, double, double, int>(), nb::arg("final_frame"),
             nb::arg("n_images"), nb::arg("spring_k"), nb::arg("climbing") = true, nb::arg("climb_after") = 5,
             nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05, nb::arg("memory") = 8)
        .def(nb::init<nb::object, nb::sequence, double, bool, int, double, double, int>(), nb::arg("final_frame"),
             nb::arg("interior_images"), nb::arg("spring_k"), nb::arg("climbing") = true, nb::arg("climb_after") = 5,
             nb::arg("ftol") = 0.05, nb::arg("max_step") = 0.05, nb::arg("memory") = 8)
        .def(
            "set_evaluator",
            [](NEB& self, const cpu::task::BondHarmonicParams& p) {
                self.evaluators.require_idle();
                const auto finite = [](double value) { return std::isfinite(value); };
                if (!std::ranges::all_of(p.K, finite) || !std::ranges::all_of(p.r0, finite))
                    throw std::invalid_argument("NEB requires finite K and r0 for each bond type");
                self.evaluators.method.set_evaluator(cpu::BondHarmonic{p.K, p.r0});
                self.needs_bonds = true;
            },
            nb::arg("evaluator"), "Append a harmonic stretch. Supply bonds and coefficients indexed by raw bond type.")
#ifdef ATV_HAS_CLASS2
        .def(
            "set_evaluator",
            [](NEB& self, const cpu::BondClass2& term) {
                self.evaluators.require_idle();
                self.evaluators.method.set_evaluator(cpu::BondClass2{term.rows()});
                self.needs_bonds = true;
            },
            nb::arg("evaluator"), "Append a Class2 bond term. Supply matching bonds on every image.")
#endif
        .def(
            "set_evaluator",
            [](NEB& self, const cpu::task::PairLJCutParams& p) {
                self.evaluators.set_categorical("set_evaluator", p, cpu::task::internal::make_pair_lj_cut(p));
            },
            nb::arg("evaluator"), "Append LJCut. Install a neighbor list covering every pair cutoff.")
        .def(
            "set_evaluator",
            [](NEB& self, const nb::callable& function) {
                self.evaluators.require_idle();
                self.evaluators.functions.push_back(function);
            },
            nb::arg("evaluator"),
            "Append a callback on a fresh Frame at continuous coordinates. Set finite "
            "meta['energy'], atoms fx, fy, fz and optionally meta['stress'] in Frame units. Keep atom "
            "identities, order, coordinates and units unchanged. Callback energy adds only to the total.")
        .def(
            "set_neighbor",
            [](NEB& self, const cpu::task::NeighborListParams& p) {
                self.evaluators.require_idle();
                self.evaluators.method.set_neighbor(cpu::NeighborList<>{p.cutoff, p.skin});
            },
            nb::arg("comp"), "Install one neighbor list for all native pair terms.")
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
