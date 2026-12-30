/// @file python/src/bindings/bind_mc.cpp
/// @brief Python bindings for the MC and KMC drivers.

#ifdef ATV_HAS_MC

#include "bind_modules.h"
#include "evaluator_setters.h"
#include "molpy_frame_bridge.h"
#include "owned_buffer.h"
#include "units_binding.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/montecarlo/gibbs.h"
#include "atomiverse/cpu/montecarlo/insert_delete_move.h"
#include "atomiverse/cpu/montecarlo/interchain_bridge_move.h"
#include "atomiverse/cpu/montecarlo/kmc.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/move_selector.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/montecarlo/rigid_moves.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "atomiverse/cpu/montecarlo/translate_move.h"
#include "atomiverse/cpu/montecarlo/transmutation_move.h"
#include "atomiverse/cpu/montecarlo/volume_move.h"
#include "atomiverse/cpu/montecarlo/wang_landau.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/observe/widom.h"
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/montecarlo/kmc.h"
#include "atomiverse/cuda/observe/widom.h"
#endif
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cpu/task/task_spec.h"
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;

namespace
{

using Verb = ATV::cpu::mc::Transaction::Verb;

/// @brief Map a Python verb name onto a `Transaction::Verb`.
/// @param name Trial direction as used by the statistics accessors.
/// @return The matching trial verb.
/// @throws std::invalid_argument (Python `ValueError`) on any other string —
///         the statistics accessors take a verb name, never free text.
Verb verb_from_name(std::string_view name)
{
    if (name == "displace")
        return Verb::Displace;
    if (name == "insert")
        return Verb::Insert;
    if (name == "delete")
        return Verb::Delete;
    if (name == "a_to_b")
        return Verb::AtoB;
    if (name == "b_to_a")
        return Verb::BtoA;
    if (name == "box")
        return Verb::Box;
    throw std::invalid_argument("unknown Monte Carlo trial verb '" + std::string(name) +
                                "'; expected one of 'displace', 'box', 'insert', 'delete', 'a_to_b', 'b_to_a' (or no "
                                "argument for the aggregate over every verb)");
}

/// @brief Copy one Frame column into a fresh, numpy-owned 1-D array.
///
/// The array owns its buffer through the shared `to_owned_array()` primitive
/// so nothing may alias either side. Unlike `result_array.h`, this converts to
/// the dtype that the molpy schema asks for.
///
/// @tparam Out numpy element type of the produced array (`double` /
///         `std::uint32_t`) — the dtype the molpy schema declares for that
///         column.
/// @tparam In Element type of the engine column being copied.
/// @param src First element of the contiguous engine column.
/// @param n Number of rows to copy.
/// @return A 1-D numpy array of length `n` holding its own buffer.
template <typename Out, typename In>
nb::object array_column(const In* src, std::size_t n)
{
    using Column = nb::ndarray<nb::numpy, Out, nb::ndim<1>>;
    return to_owned_array<Column>(std::span<const In>(src, n), {n}).cast();
}

/// @brief Replace the molpy `atoms` block with one at the chain's current
///        population, through the molpy Python API (GIL held).
///
/// Seed the new row count with mass and the supplied identity columns.
/// Leave mutable columns to to_molpy so unset fields stay absent.
///
/// @param frame_obj The `molpy.Frame` whose `atoms` block is replaced.
/// @param work Accepted Frame with the new rows in destination units.
void rebuild_atoms_block(const nb::object& frame_obj, const cpu::Frame& work)
{
    const auto n = static_cast<std::size_t>(work.nlocal());
    nb::object block = nb::module_::import_("molpy").attr("Block")();
    nb::object insert = block.attr("insert");
    insert("mass", array_column<double>(work.span(kAtom_mass).data(), n));
    // One molpy column per Frame column: species Z <-> atomic_number,
    // force-field type <-> type_id, each only when the Frame carries it.
    if (work.has("atoms", kAtom_atomic_number.key))
        insert("atomic_number", array_column<std::uint32_t>(work.span(kAtom_atomic_number).data(), n));
    if (work.has("atoms", kAtom_type.key))
        insert("type_id", array_column<std::uint32_t>(work.span(kAtom_type).data(), n));
    frame_obj["atoms"] = block;
}

constexpr std::string_view kExchangeColumns[]{
    "x",   "y",  "z",  "vx", "vy", "vz", "fx", "fy", "fz", "mass", "charge", "type_id", "atomic_number",
    "tag", "ix", "iy", "iz"};

// A population change rebuilds every atom column. Reject spectator
// annotations that the generic geometry importer may otherwise leave behind.
cpu::Frame gibbs_box(const nb::object& object)
{
    auto ref = borrow_molpy_frame(object);
    if (molrs::frame_block_names(*ref).size() != 1 || !molrs::frame_has_block(*ref, "atoms"))
        throw std::invalid_argument("Gibbs requires only an atoms block");
    const auto atoms = object["atoms"];
    const auto keys = atoms.attr("keys")();
    for (const auto* required : {"x", "y", "z", "mass", "tag"})
    {
        if (!nb::cast<bool>(keys.attr("__contains__")(required)))
            throw std::invalid_argument(std::string("Gibbs requires atoms.") + required + " even for empty boxes");
    }
    for (const auto& key : keys)
    {
        const auto name = nb::cast<std::string>(key);
        if (std::ranges::find(kExchangeColumns, name) == std::end(kExchangeColumns))
            throw std::invalid_argument("Gibbs cannot transfer atoms." + name);
    }
    // Keep mass and position in the same native units during block replacement.
    return cpu::internal::materialize(*ref, cpu::internal::EmptyHost::allow);
}

nb::tuple run_gibbs(cpu::mc::Gibbs& chain, const nb::object& a, const nb::object& b, BigInt n_trials)
{
    if (cpu::task::LauncherGate{}.active())
        throw std::runtime_error("Gibbs requires a single rank");
    if (a.is(b))
        throw std::invalid_argument("Gibbs requires distinct Frames");
    auto first = gibbs_box(a);
    auto second = gibbs_box(b);
    auto left = a.attr("copy")();
    auto right = b.attr("copy")();
    const auto before = chain.accepts();
    {
        nb::gil_scoped_release release;
        chain.run(first, second, n_trials);
    }
    if (chain.accepts() != before)
    {
        // Even when the populations return to their starting values,
        // identities and masses can have changed on both sides.
        rebuild_atoms_block(left, first);
        rebuild_atoms_block(right, second);
    }
    cpu::to_molpy(first, *borrow_molpy_frame(left));
    cpu::to_molpy(second, *borrow_molpy_frame(right));
    return nb::make_tuple(left, right);
}

/// Owns the working Frame before the driver so it outlives teardown.
class McHandle
{
  public:
    McHandle(std::uint64_t seed, const std::optional<std::string>& units)
        : McHandle(std::make_unique<cpu::mc::MC>(seed), units)
    {
    }
    McHandle(double temperature, std::uint64_t seed, const std::optional<std::string>& units)
        : McHandle(std::make_unique<cpu::mc::MC>(temperature, seed), units)
    {
    }

    // A live chain owns a frame the driver points at and components that were
    // built against it; neither copies nor moves meaningfully, and the binding
    // probes both traits. Deleting them keeps the probes honest.
    McHandle(const McHandle&) = delete;
    McHandle& operator=(const McHandle&) = delete;
    McHandle(McHandle&&) = delete;
    McHandle& operator=(McHandle&&) = delete;
    ~McHandle() = default;

    [[nodiscard]] cpu::mc::MC& driver() { return *driver_; }
    [[nodiscard]] const cpu::mc::MC& driver() const { return *driver_; }

    template <typename Params, typename Evaluator>
    void set_categorical(const char* setter, const Params& /*unused*/, Evaluator evaluator)
    {
        require_configurable_(setter);
        driver_->set_evaluator(std::move(evaluator));
    }

    template <typename Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* /*unused*/)
    {
        require_configurable_("set_evaluator");
        driver_->set_evaluator_ref(evaluator);
    }

    template <typename Evaluator>
    void set_unmirrored_evaluator(Evaluator evaluator, const char* /*unused*/, bool /*unused*/)
    {
        require_configurable_("set_evaluator");
        driver_->set_evaluator(std::move(evaluator));
    }

    /// @brief Install the neighbor list in its MC-correct form.
    ///
    /// delay = 0, because an accepted trial move can push an atom past the skin at any
    /// trial. A deferred displacement check would score the next trial against a stale list.
    ///
    /// @param p Cutoff [Å] and skin [Å], as the shared task mirror.
    void set_neighbor(const cpu::task::NeighborListParams& p) const
    {
        require_configurable_("set_neighbor");
        driver_->set_neighbor(cpu::NeighborList<>{p.cutoff, p.skin, 1, 0, true});
    }

    void set_mover(std::shared_ptr<cpu::Mover> mover)
    {
        require_configurable_("set_mover");
        if (!mover)
            throw std::invalid_argument("set_mover requires a Mover");
        driver_->set_mover_ref(*mover);
        mover_ = std::move(mover);
    }

    /// @brief Advance the chain by `n_trials` trial moves.
    ///
    /// The FIRST call materializes the working frame from `frame_obj` and
    /// compiles the plan; every later call continues the same chain, so edits
    /// made to the molpy Frame between calls are ignored.
    ///
    /// @param frame_obj A `molpy.Frame`; results are written back into it.
    /// @param n_trials Number of trial moves to attempt in this call.
    /// @throws std::runtime_error under the MPI launcher, or from `build()`
    ///         when a required component (Mover / energy source / neighbor
    ///         list) is missing.
    BigInt run(const nb::object& frame_obj, BigInt n_trials)
    {
        if (n_trials < 0)
            throw std::invalid_argument("MC step budget must be nonnegative");
        // Probed FIRST, before any frame work: there is no MC task in the
        // launcher protocol, so under a multi-rank host every rank would
        // silently sample its own independent chain and the gathered answer
        // would be one of them, not their average.
        const cpu::task::LauncherGate gate;
        if (gate.active())
        {
            throw std::runtime_error("Monte Carlo is single-rank by design (no MC task exists in "
                                     "the launcher protocol); run this script outside "
                                     "atomiverse-launcher / on one rank.");
        }
        if (!built_)
        {
            driver_->build();
            built_ = true;
        }
        auto fref = borrow_molpy_frame(frame_obj);
        // Check the destination on every call, even when resuming a materialized chain.
        const bool exchange = mover_ && mover_->changes_population();
        if (exchange)
        {
            for (const auto& raw : molrs::frame_block_columns(*fref, "atoms"))
            {
                const std::string_view key{raw.data(), raw.size()};
                if (std::ranges::find(kExchangeColumns, key) == std::end(kExchangeColumns))
                {
                    throw std::invalid_argument("InsertDeleteMove cannot assign atoms." + std::string(key) +
                                                " to new guests. Remove this column before run().");
                }
            }
        }
        if (!materialized_)
        {
            if (mover_ && mover_->changes_connectivity())
                validate_annotations_(frame_obj);
            work_ = cpu::from_molpy_for_run(*fref, driver_->units().name());
            materialized_ = true;
        }
        const auto deletions = exchange ? driver_->accepts(Verb::Delete) : 0;
        BigInt completed = 0;
        {
            nb::gil_scoped_release release;
            completed = driver_->run(work_, n_trials);
        }
        write_back_(frame_obj, *fref, exchange && driver_->accepts(Verb::Delete) != deletions);
        return completed;
    }

    /// @brief Trials of one verb, or of every verb when `verb` is omitted.
    /// @param verb Trial verb name, or `std::nullopt` for the aggregate.
    /// @return Attempt count across every `run()` call so far.
    [[nodiscard]] long long attempts(const std::optional<std::string>& verb) const
    {
        return verb ? driver_->attempts(verb_from_name(*verb)) : driver_->attempts();
    }

    /// @brief Accepted trials of one verb, or of every verb.
    /// @param verb Trial verb name, or `std::nullopt` for the aggregate.
    /// @return Accept count across every `run()` call so far.
    [[nodiscard]] long long accepts(const std::optional<std::string>& verb) const
    {
        return verb ? driver_->accepts(verb_from_name(*verb)) : driver_->accepts();
    }

    /// @brief Accepted fraction, in [0, 1].
    /// @param verb Trial verb name, or `std::nullopt` for the aggregate.
    /// @return accepts / attempts, or 0.0 when nothing was attempted.
    [[nodiscard]] double acceptance_ratio(const std::optional<std::string>& verb) const
    {
        return verb ? driver_->acceptance_ratio(verb_from_name(*verb)) : driver_->acceptance_ratio();
    }

    /// @brief Number of atoms in the chain's current configuration.
    /// @return `nlocal` of the working frame, or 0 before the first `run()`
    ///         (no chain exists yet, so there is no configuration to count).
    [[nodiscard]] int n_atoms() const { return materialized_ ? work_.nlocal() : 0; }

    /// @brief Refuse a configuration change once the chain has started.
    ///
    /// The execution plan is compiled exactly once, on the first `run()`
    /// (`Driver::build` consumes its pending list, so it is not a repeatable
    /// operation). A setter called afterwards would therefore have no effect
    /// on the running chain — silently, which is the worst outcome — so it
    /// fails loud instead.
    ///
    /// @param setter Name of the setter being refused, for the message.
    /// @throws std::runtime_error when the chain is already running.
    void require_configurable_(const char* setter) const
    {
        if (built_)
        {
            throw std::runtime_error(std::string(setter) + ": the sampler has already run and the execution plan is "
                                                           "compiled once, so this would silently do nothing. "
                                                           "Configure the sampler fully before the first run(); a "
                                                           "different configuration means a new sampler object, which "
                                                           "is also what starts a fresh chain.");
        }
    }

  protected:
    McHandle(std::unique_ptr<cpu::mc::MC> sampler, const std::optional<std::string>& units)
        : driver_(std::move(sampler))
    {
        driver_->set_units(ATV::python::resolve_units(units));
    }

  private:
    // The driver is destroyed first: it points at the frame and the mover.
    cpu::Frame work_{0};
    std::shared_ptr<cpu::Mover> mover_;
    std::unique_ptr<cpu::mc::MC> driver_;

    /// @brief Export the working frame into the molpy Frame it came from.
    ///
    /// `cpu::to_molpy` writes into the EXISTING `atoms` block, so it is valid
    /// only while the row count still matches; μVT changes it, and molpy
    /// rejects a block whose columns disagree in length (`RaggedAxis0`). The
    /// rebuild below re-establishes the block at the new N first; `to_molpy`
    /// then fills x/v/f, charge, image, tag, the box and the typed metadata as
    /// on every other driver path.
    ///
    /// @param frame_obj The `molpy.Frame` (needed for the Python-API rebuild).
    /// @param fref The same frame borrowed as a CXX handle.
    /// @param deleted A deletion may move a host even if an insertion restores the length.
    void write_back_(const nb::object& frame_obj, molrs::FrameRef& fref, bool deleted)
    {
        const auto rows = molrs::frame_block_n_rows(fref, "atoms");
        const bool rebuild = deleted || rows != static_cast<std::int64_t>(work_.nlocal());
        if (rebuild)
        {
            // Export generated tags and zero defaults even for deletion-only runs.
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz, kAtom_charge})
                work_.span(key);
            work_.span(kAtom_tag);
            work_.span(kAtom_image);
        }
        const bool semigrand = dynamic_cast<const cpu::mc::TransmutationMove*>(mover_.get()) != nullptr;
        // Only equilibrium chains have a mover. Kinetic events leave spectator forces alone.
        if (mover_ && !semigrand)
        {
            // Energy-only trials leave imported forces stale, even on rows moved by deletion.
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                std::fill_n(work_.span(key).data(), work_.nlocal(), 0);
        }
        // Mass is immutable in ordinary exports. Seed it from the same converted
        // snapshot as the mutable columns when a deletion has reordered the rows.
        const auto converted = cpu::internal::converted_for_export(work_, fref);
        const auto& output = converted ? *converted : work_;
        if (rebuild)
            rebuild_atoms_block(frame_obj, output);
        cpu::to_molpy(output, fref, false);
        if (semigrand)
        {
            nb::object atoms = frame_obj["atoms"];
            const auto types = array_column<std::uint32_t>(work_.span(kAtom_type).data(), work_.nlocal());
            atoms.attr("insert")("type_id",
                                 types.attr("astype")(atoms["type_id"].attr("dtype"), nb::arg("copy") = false));
            frame_obj["atoms"] = atoms;
        }
        if (driver_->changed_connectivity())
            write_connectivity_(frame_obj);
    }

    static void validate_annotations_(const nb::object& frame_obj)
    {
        if (!nb::cast<bool>(frame_obj.attr("keys")().attr("__contains__")("bonds")))
            throw std::invalid_argument("Connectivity-changing MC requires a bonds block");
        const auto np = nb::module_::import_("numpy");
        for (const bool angular : {false, true})
        {
            const char* block = angular ? "angles" : "bonds";
            if (angular && !nb::cast<bool>(frame_obj.attr("keys")().attr("__contains__")(block)))
                continue;
            const nb::object topology = frame_obj[block];
            for (const auto& key : topology.attr("keys")())
            {
                const auto name = nb::cast<std::string>(key);
                if (name == "atomi" || name == "atomj" || (angular && name == "atomk"))
                    continue;
                const nb::object values = np.attr("asarray")(topology[key]);
                if (nb::len(values) > 1 &&
                    !nb::cast<bool>(np.attr("all")(np.attr("equal")(values, values[0])).attr("item")()))
                {
                    throw std::invalid_argument("Connectivity-changing MC requires "
                                                "uniform topology annotations");
                }
            }
        }
    }

    void write_connectivity_(const nb::object& frame_obj)
    {
        const auto& index = work_.meta.get(cpu::kTagIndex);
        const auto count = work_.span(kAtom_num_bond);
        const auto target = work_.span(kAtom_bond_atom);
        std::vector<std::uint32_t> from;
        std::vector<std::uint32_t> to;
        for (int row = 0; row < work_.nlocal(); ++row)
        {
            for (int col = 0; col < count[row]; ++col)
            {
                from.push_back(row);
                to.push_back(index.at(target(row, col)));
            }
        }
        auto bonds = frame_obj["bonds"].attr("copy")();
        bonds.attr("insert")("atomi", array_column<std::uint32_t>(from.data(), from.size()));
        bonds.attr("insert")("atomj", array_column<std::uint32_t>(to.data(), to.size()));
        frame_obj["bonds"] = std::move(bonds);
        const auto angles = work_.span(kAtom_num_angle);
        const auto ends = work_.span(kAtom_angle_atom);
        from.clear();
        to.clear();
        std::vector<std::uint32_t> centers;
        for (int row = 0; row < work_.nlocal(); ++row)
        {
            for (int col = 0; col < angles[row]; ++col)
            {
                from.push_back(index.at(ends(row, 2 * col)));
                centers.push_back(row);
                to.push_back(index.at(ends(row, 2 * col + 1)));
            }
        }
        if (centers.empty())
            return;
        auto block = frame_obj["angles"].attr("copy")();
        block.attr("insert")("atomi", array_column<std::uint32_t>(from.data(), from.size()));
        block.attr("insert")("atomj", array_column<std::uint32_t>(centers.data(), centers.size()));
        block.attr("insert")("atomk", array_column<std::uint32_t>(to.data(), to.size()));
        frame_obj["angles"] = std::move(block);
    }

    bool built_ = false;        ///< Has the execution plan been compiled?
    bool materialized_ = false; ///< Does `work_` hold a live chain?
};

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
struct CudaKmcHandle
{
    ATV::cuda::mc::KMC driver;
    std::string units;
    CudaKmcHandle(std::uint64_t seed, const std::optional<std::string>& style)
        : driver(seed), units(ATV::python::resolve_units(style))
    {
    }

    std::vector<BigInt> run(const std::vector<nb::object>& objects, BigInt budget,
                            std::vector<ATV::cuda::mc::KMC::Record>* history = nullptr)
    {
        if (cpu::task::LauncherGate{}.active())
            throw std::runtime_error("KMC requires a single rank");
        std::vector<cpu::Frame> frames;
        frames.reserve(objects.size());
        std::unordered_set<PyObject*> seen;
        for (auto& obj : objects)
        {
            if (!seen.insert(obj.ptr()).second)
                throw std::invalid_argument("Use distinct KMC Frames");
            frames.push_back(cpu::from_molpy_for_run(*borrow_molpy_frame(obj), units));
        }
        auto counts = history ? std::vector<BigInt>{driver.run(frames.front(), budget, history)}
                              : driver.run_ensemble(frames, budget);
        for (size_t i = 0; i < frames.size(); ++i)
            cpu::to_molpy(frames[i], *borrow_molpy_frame(objects[i]));
        return counts;
    }
};
#endif

struct KmcHandle : McHandle
{
    KmcHandle(std::uint64_t seed, const std::optional<std::string>& units)
        : McHandle(std::make_unique<cpu::mc::KMC>(seed), units)
    {
    }

    void set_event(std::shared_ptr<cpu::mc::Event> event)
    {
        require_configurable_("set_event");
        dynamic_cast<cpu::mc::KMC&>(driver()).set_event(std::move(event));
    }

    void set_selector(std::shared_ptr<cpu::mc::EventSelector> selector)
    {
        require_configurable_("set_selector");
        dynamic_cast<cpu::mc::KMC&>(driver()).set_selector(std::move(selector));
    }
};

void bind_mc_methods(nb::class_<McHandle>& cls)
{
    using Handle = McHandle;
    ATV::python::bind_units(
        cls, [](Handle& h) -> cpu::mc::MC& { return h.driver(); },
        [](const Handle& h, const char* s) { h.require_configurable_(s); });
    cls.def("set_neighbor", &Handle::set_neighbor, nb::arg("comp"),
            "Install the neighbor list, with a displacement check on every "
            "trial.")
        .def("set_mover", &Handle::set_mover, nb::arg("mover"),
             "Install a mover. Use MoveSelector to draw from a weighted mix.")
        .def("run", &Handle::run, nb::arg("frame"), nb::arg("n_trials"),
             "Advance a molpy.Frame by up to n_trials equilibrium trials, "
             "including rejections. Returns the number of trials performed. "
             "Consecutive calls continue the same chain.")
        .def(
            "current_energy", [](const Handle& self) { return static_cast<double>(self.driver().current_energy()); },
            "Energy [energy] of the current (last-accepted) configuration. A "
            "rejected trial's energy never survives — this is the same value "
            "written to frame.meta['energy'].")
        .def("attempts", &Handle::attempts, nb::arg("verb") = std::optional<std::string>{},
             "Trial moves attempted across every run() call.\n\n"
             "A VERB is what kind of move a trial turned out to be: "
             "'displace' (one atom moved), 'box' (the cell rescaled), "
             "'insert' / 'delete' (one atom added or removed), 'a_to_b' / 'b_to_a' (label flip). Pass one of "
             "those names for that verb alone; an unknown name raises "
             "ValueError.\n\n"
             "With no argument you get the aggregate, which also counts the "
             "trials that ended up with NO verb — a deletion drawn with "
             "no guests, or a volume draw that would have taken V <= 0. "
             "Those are real, decided trials (always rejected), so the "
             "aggregate is exactly the number of trials run so far, while "
             "the named verbs can sum to less.")
        .def("accepts", &Handle::accepts, nb::arg("verb") = std::optional<std::string>{},
             "Trial moves accepted across every run() call; same verb "
             "argument as attempts().")
        .def("acceptance_ratio", &Handle::acceptance_ratio, nb::arg("verb") = std::optional<std::string>{},
             "Accepted fraction in [0, 1] (0 when nothing was attempted); "
             "same verb argument as attempts(). Acceptance alone does not "
             "measure how well a chain explores the ensemble.")
        .def("n_atoms", &Handle::n_atoms,
             "All owned atoms, including hosts in a mixture. "
             "0 before the first run(), when no chain "
             "exists yet.");
}

template <class Estimator>
void bind_widom(nb::module_& m, const char* name)
{
    nb::class_<Estimator> estimator(m, name,
                                    "Snapshot insertion in reduced lj units (kB = 1). "
                                    "Temperature must be finite and strictly positive. "
                                    "Use one estimator per sampling thread.");
    estimator
        .def(nb::init<double, double, double, double, int, std::uint64_t>(), nb::arg("temperature"), nb::arg("epsilon"),
             nb::arg("sigma"), nb::arg("cutoff"), nb::arg("n_trials") = 1000, nb::arg("seed") = 1,
             "Cut-and-shifted Lennard-Jones interaction.")
        .def(nb::init<double, double, int, std::uint64_t, cpu::WidomPotential>(), nb::arg("temperature"),
             nb::arg("diameter"), nb::arg("n_trials"), nb::arg("seed"), nb::arg("potential"),
             "Use WidomPotential.hard_sphere with center exclusion distance "
             "diameter.")
        .def(
            "sample",
            [](Estimator& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                const auto host = cpu::internal::materialize(*ref, cpu::internal::EmptyHost::allow);
                units::require_frame_units(host, units::Style::lj);
                nb::gil_scoped_release release;
                self.sample(host);
            },
            nb::arg("frame"),
            "Accumulate n_trials on a periodic lj Frame without modifying it. "
            "Nonfinite coordinates raise ValueError before any trials.")
        .def("reset", &Estimator::reset, "Clear the totals and restart the seeded sequence.")
        .def_prop_ro("boltzmann_avg", &Estimator::boltzmann_avg,
                     "Mean insertion weight, zero before sampling. May "
                     "underflow to zero or overflow to infinity.")
        .def_prop_ro("mu_ex", &Estimator::mu_ex,
                     "Excess chemical potential in reduced energy units, NaN "
                     "until a finite insertion energy is sampled.")
        .def_prop_ro("n_insertions", &Estimator::n_insertions, "Total attempts, including overlaps.");
    if constexpr (std::is_same_v<Estimator, cpu::Widom>)
    {
        estimator
            .def(nb::init<double, int, const std::vector<LJTypeCoeff>&, double, int, std::uint64_t>(),
                 nb::arg("temperature"), nb::arg("probe_type"), nb::arg("coeffs"), nb::arg("cutoff"),
                 nb::arg("n_trials") = 1000, nb::arg("seed") = 1,
                 "Shifted LJ probe with explicit symmetric coefficients for every occupied host type.")
            .def_prop_ro("probe_type", &Estimator::probe_type, "Force-field type of the inserted probe.")
            .def_prop_ro("coeffs", &Estimator::coeffs, nb::rv_policy::copy,
                         "Explicit probe-host rows in input order, including optional cutoff overrides.")
            .def(
                "set_neighbor",
                [](Estimator& self, const cpu::task::NeighborListParams& p) {
                    self.set_neighbor(cpu::NeighborList<>{p.cutoff, p.skin});
                },
                nb::arg("neighbor"), "Register a list covering all pair cutoffs without its skin.")
            .def(
                "sample",
                [](Estimator& self, const nb::object& host, const nb::object& sites) {
                    auto host_ref = borrow_molpy_frame(host);
                    auto sites_ref = borrow_molpy_frame(sites);
                    const auto frame = cpu::internal::materialize(*host_ref, cpu::internal::EmptyHost::allow);
                    const auto points = cpu::internal::materialize(*sites_ref, cpu::internal::EmptyHost::allow);
                    nb::gil_scoped_release release;
                    self.sample(frame, points);
                },
                nb::arg("host"), nb::arg("sites"), "Sample one trial per site without drawing random numbers.")
            .def_prop_ro("trial_energies", &Estimator::trial_energies, "Last typed insertion energies in site order.")
            .def_prop_ro("trial_weights", &Estimator::trial_weights, "Last typed Boltzmann weights in site order.")
            .def_prop_ro("trial_forces", &Estimator::trial_forces,
                         "Last forces on probes, NaN at repulsive coincidences.");
    }
}

} // namespace

/// @brief Register the Monte Carlo surface on the `_atomiverse` module.
/// @param m The extension module under construction.
void bind_mc(nb::module_& m)
{
    using cpu::mc::Gibbs;
    nb::class_<Gibbs>(m, "Gibbs",
                      "Exchange particles between two periodic boxes. Supply dv_max (run length cubed) "
                      "and volume_probability in (0, 1] together to exchange volume. Use 1 for fixed counts.")
        .def(
            "__init__",
            [](Gibbs* self, double temperature, std::uint64_t seed, const std::optional<std::string>& units,
               std::optional<double> dv_max, std::optional<double> volume_probability) {
                const auto style = ATV::python::resolve_units(units);
                if (dv_max.has_value() != volume_probability.has_value())
                    throw std::invalid_argument("Gibbs requires dv_max and volume_probability together");
                std::optional<Gibbs::VolumeExchange> volume;
                if (dv_max)
                    volume = Gibbs::VolumeExchange{*dv_max, *volume_probability};
                new (self) Gibbs(temperature, seed, volume);
                self->set_units(style);
            },
            nb::arg("temperature"), nb::arg("seed"), nb::arg("units") = nb::none(), nb::kw_only(),
            nb::arg("dv_max") = nb::none(), nb::arg("volume_probability") = nb::none())
        .def(
            "set_neighbor",
            [](Gibbs& self, int box, const cpu::task::NeighborListParams& p) {
                self.set_neighbor(box, cpu::NeighborList<>{p.cutoff, p.skin});
            },
            nb::arg("box"), nb::arg("comp"), "Register a covering neighbor list for box 0 or 1.")
        .def(
            "set_evaluator",
            [](Gibbs& self, int box, const cpu::task::PairLJCutParams& p) {
                self.set_evaluator(box, cpu::task::internal::make_pair_lj_cut(p));
            },
            nb::arg("box"), nb::arg("comp"), "Register an independent LJCut evaluator for box 0 or 1.")
        .def("run", &run_gibbs, nb::arg("a"), nb::arg("b"), nb::arg("n_trials"),
             "Return two scored copies. Continue the seeded stream with a, b = chain.run(a, b, n_trials). "
             "Supply matching units, masses and globally unique int32 tags even at zero rows. "
             "Each tag must leave room for its successor in the native tag type (exclude 2147483647 with 32-bit IDs).")
        .def_prop_ro("attempts", &Gibbs::attempts)
        .def_prop_ro("accepts", &Gibbs::accepts)
        .def_prop_ro(
            "last",
            [](const Gibbs& self) -> nb::object {
                if (!self.last())
                    return nb::none();
                const auto& t = *self.last();
                nb::dict result;
                result["donor"] = t.donor;
                result["delta_volume"] = t.delta_volume;
                result["tag"] = t.tag;
                result["position"] = t.position;
                result["delta_energy"] = t.delta_energy;
                result["log_ratio"] = t.log_ratio;
                result["accepted"] = t.accepted;
                return result;
            },
            "Last trial with donor or signed delta_volume for box 0, or None before the first draw.");

    nb::enum_<cpu::WidomPotential>(m, "WidomPotential", "Ghost interaction model.")
        .value("lj_cut", cpu::WidomPotential::lj_cut)
        .value("hard_sphere", cpu::WidomPotential::hard_sphere);

    bind_widom<cpu::Widom>(m, "Widom");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_widom<ATV::cuda::Widom>(m, "_CudaWidom");
#endif

    // ── Movers ──
    //
    // The real C++ components, not task params mirrors: MC has no launcher task.

    nb::class_<cpu::Mover>(m, "_Mover");

    nb::class_<cpu::mc::TransmutationMove, cpu::Mover>(
        m, "TransmutationMove", "Flip one uniformly chosen A or B type_id. Requires equal masses and set_semigrand.")
        .def(nb::init<int, int>(), nb::arg("type_a"), nb::arg("type_b"))
        .def_prop_ro("type_a", &cpu::mc::TransmutationMove::type_a, "Reference force-field type ID.")
        .def_prop_ro("type_b", &cpu::mc::TransmutationMove::type_b, "Type ID favoured by positive delta_mu.");

    nb::class_<cpu::mc::TranslateMove, cpu::Mover>(
        m, "TranslateMove",
        "Single-particle displacement: pick one atom uniformly at random and "
        "move it by an independent uniform draw in [-delta, delta] on each "
        "axis. The displaced atom is wrapped back into the primary cell, so "
        "coordinates stay bounded over a long chain.\n\n"
        "The proposal is SYMMETRIC — proposing the reverse displacement is "
        "exactly as likely as proposing the forward one — so the two "
        "proposal probabilities cancel in the acceptance ratio and nothing "
        "but the energy is left, which is what makes the plain "
        "min(1, exp(-dE/(k_B T))) Metropolis rule correct here.\n\n"
        "delta [length] is the knob that sets the acceptance ratio: too large "
        "and "
        "many trials may be rejected. A very small displacement can give "
        "a high acceptance ratio with slow exploration.")
        .def(nb::init<double>(), nb::arg("delta"), "Construct with the displacement half-width delta [length] (> 0).");

    nb::class_<cpu::mc::RigidTranslateMove, cpu::Mover>(
        m, "RigidTranslateMove",
        "Select a bonded component uniformly and translate it by independent uniform "
        "components in [-delta, delta] (run length units). Isolated atoms stay fixed. "
        "Use a separate instance for each live chain.")
        .def(nb::init<double>(), nb::arg("delta"))
        .def_prop_ro("delta", &cpu::mc::RigidTranslateMove::delta);

    nb::class_<cpu::mc::RigidRotateMove, cpu::Mover>(
        m, "RigidRotateMove",
        "Select a bonded component uniformly and rotate around its mass center about "
        "an isotropic axis by a uniform angle in [-max_angle, max_angle] radians. "
        "Supply positive masses and minimum-image bonds with no periodic winding. "
        "Use a separate instance for each live chain.")
        .def(nb::init<double>(), nb::arg("max_angle"))
        .def_prop_ro("max_angle", &cpu::mc::RigidRotateMove::max_angle);

    nb::class_<cpu::mc::VolumeMove, cpu::Mover>(m, "VolumeMove",
                                                "Isotropic volume change for NPT-MC: draw dV uniformly in [-dv_max, "
                                                "dv_max], then scale the cell and every atom position by the same "
                                                "factor (V'/V)^(1/3) — isotropic meaning the three cell edges are "
                                                "stretched by that one factor, so the cell keeps its shape.\n\n"
                                                "Drawing the new volume uniformly IN V (rather than in ln V) is what "
                                                "pairs with the N k_B T ln(V'/V) term of the NptMC acceptance rule; "
                                                "the two belong together and neither is a free choice. A draw that "
                                                "would make the volume zero or negative is rejected outright, with "
                                                "no acceptance test at all.\n\n"
                                                "Every atom moves, so a volume trial costs one full-frame energy "
                                                "just like any other trial — but it is the only move that samples "
                                                "the volume, so do not starve it in the MoveSelector weights.")
        .def(nb::init<double>(), nb::arg("dv_max"), "Construct with the volume half-width dv_max [volume] (> 0).");

    nb::class_<cpu::mc::InsertDeleteMove, cpu::Mover>(
        m, "InsertDeleteMove",
        "Grand-canonical insertion/deletion of a single species: with equal "
        "probability either insert one atom at a uniform position in the cell "
        "or delete one uniformly chosen guest.\n\n"
        "A deletion drawn with no guests is simply rejected. An inserted "
        "atom carries the configured identity and mass and nothing else: zero "
        "velocity, zero charge, no bonds, and a freshly allocated atom tag "
        "(never a recycled one). The Frame must be unbonded. By default every "
        "atom must be a neutral guest. With allow_hosts=True rows differing "
        "in type_id or atomic_number (where present) remain as interacting hosts. "
        "Guests, mover and GCMC policy must use the same mass.")
        .def(nb::init<int, int, double, bool>(), nb::arg("type"), nb::arg("atomic_number"), nb::arg("mass"),
             nb::arg("allow_hosts") = false,
             "Construct with the force-field type (> 0), the species "
             "atomic_number (Z, 0..118) and the mass [mass] (> 0) stamped on "
             "inserted atoms.\n\n"
             "Each identity is written only where the frame carries it: "
             "type goes to the 'type_id' column and atomic_number to the "
             "'atomic_number' column, so an inserted Ar atom of LJ type 1 is "
             "InsertDeleteMove(type=1, atomic_number=18, mass=39.948) and "
             "comes back out in both rebuilt columns. Extra atom annotations "
             "raise ValueError before any trials.")
        .def_prop_ro("allow_hosts", &cpu::mc::InsertDeleteMove::allow_hosts,
                     "Whether atoms of other identities may remain as hosts.");

    nb::class_<cpu::mc::MoveSelector, cpu::Mover>(
        m, "MoveSelector",
        "A Mover of Movers: each trial it draws ONE child move type with the "
        "configured weights and fires exactly that one.\n\n"
        "This is how a mixed ensemble is built — NPT as displacements + "
        "volume moves, muVT as displacements + insert/delete. Registering two "
        "movers side by side would instead fire both every trial, which is "
        "not a Monte Carlo trial at all.")
        .def(nb::init<>(), "Construct an empty selector; populate with add(). A selector "
                           "that reaches run() with no child raises RuntimeError.")
        .def("add", &cpu::mc::MoveSelector::add_child, nb::arg("mover"), nb::arg("weight"), nb::rv_policy::reference,
             "Add a mover with a positive relative trial weight.");

    using TagPaths = std::vector<std::vector<TagInt>>;
    nb::class_<cpu::mc::PolymerRotationMove, cpu::Mover>(m, "_PolymerRotationMove");
    nb::class_<cpu::mc::TorsionMove, cpu::mc::PolymerRotationMove>(m, "TorsionMove",
                                                                   "Rotate the moving fragment of a directed bond.")
        .def(nb::init<const std::vector<std::array<TagInt, 2>>&, double>(), nb::arg("paths"), nb::arg("max_angle"));
    nb::class_<cpu::mc::EndMerRotationMove, cpu::mc::PolymerRotationMove>(
        m, "EndMerRotationMove", "Rotate the last bead of each candidate terminal path.")
        .def(nb::init<const std::vector<std::array<TagInt, 3>>&, double>(), nb::arg("paths"), nb::arg("max_angle"));
    nb::class_<cpu::mc::LibrationMove, cpu::mc::PolymerRotationMove>(
        m, "LibrationMove", "Rotate the interior bead and its branches between fixed anchors.")
        .def(nb::init<const std::vector<std::array<TagInt, 3>>&, double>(), nb::arg("paths"), nb::arg("max_angle"));
    nb::class_<cpu::mc::DimerFlipMove, cpu::mc::PolymerRotationMove>(
        m, "DimerFlipMove", "Rotate two interior beads and their branches between fixed anchors.")
        .def(nb::init<const std::vector<std::array<TagInt, 4>>&, double>(), nb::arg("paths"), nb::arg("max_angle"));
    nb::class_<cpu::mc::PivotMove, cpu::mc::PolymerRotationMove>(
        m, "PivotMove",
        "Rotate one side of a directed bond about an isotropic axis through "
        "the pivot.")
        .def(nb::init<const std::vector<std::array<TagInt, 2>>&, double>(), nb::arg("paths"), nb::arg("max_angle"));
    nb::class_<cpu::mc::PolymerClosureMove, cpu::Mover>(m, "_PolymerClosureMove")
        .def_prop_ro("forward_count", &cpu::mc::PolymerClosureMove::forward_count,
                     "Forward choices on the last proposal, or None.")
        .def_prop_ro("reverse_count", &cpu::mc::PolymerClosureMove::reverse_count,
                     "Reverse choices on the last proposal, or None.")
        .def_prop_ro("log_proposal_ratio", &cpu::mc::PolymerClosureMove::log_proposal_ratio,
                     "Last log correction without energy, or None.");
    nb::class_<cpu::mc::ConRotMove, cpu::mc::PolymerClosureMove>(
        m, "ConRotMove", "Concerted rotation with fixed end positions and orientations.")
        .def(nb::init<const std::vector<std::array<TagInt, 8>>&, double, bool>(), nb::arg("paths"),
             nb::arg("max_angle"), nb::arg("all_roots") = false,
             "Rotate by up to max_angle radians. Set all_roots to sample all "
             "admissible closures uniformly. The default follows one local "
             "branch.");
    nb::class_<cpu::mc::InterphaseRotationMove, cpu::Mover>(
        m, "InterphaseRotationMove",
        "Rotate four consecutive mobile beads by complete concerted closure. "
        "Use fixed linear chains and atoms.group_mask labels 0 (mobile) and 1 or 2 (frozen lamella). "
        "Each mobile span needs at least four beads and two matching frozen labels at each end. "
        "Use a separate mover for each live sampler.")
        .def(nb::init<double>(), nb::arg("max_angle"), "Maximum absolute driver rotation in radians, in (0, pi].")
        .def_prop_ro("max_angle", &cpu::mc::InterphaseRotationMove::max_angle,
                     "Maximum absolute driver rotation in radians.")
        .def_prop_ro("loop_count", &cpu::mc::InterphaseRotationMove::loop_count, "Segments returning to one lamella.")
        .def_prop_ro("tie_count", &cpu::mc::InterphaseRotationMove::tie_count, "Segments joining different lamellae.")
        .def_prop_ro("forward_count", &cpu::mc::InterphaseRotationMove::forward_count, "Forward choices or None.")
        .def_prop_ro("reverse_count", &cpu::mc::InterphaseRotationMove::reverse_count, "Reverse choices or None.")
        .def_prop_ro("log_proposal_ratio", &cpu::mc::InterphaseRotationMove::log_proposal_ratio,
                     "Last log correction without energy, or None for an invalid proposal.");
    nb::class_<cpu::mc::ParallelRotationMove, cpu::mc::PolymerClosureMove>(m, "ParallelRotationMove",
                                                                           "Parallel rotation with a translating tail.")
        .def(nb::init<const std::vector<std::array<TagInt, 6>>&, double, bool>(), nb::arg("paths"),
             nb::arg("max_angle"), nb::arg("all_roots") = false,
             "Rotate by up to max_angle radians. Set all_roots to sample all "
             "admissible closures uniformly. The default follows one local "
             "branch.");
    nb::class_<cpu::mc::AtomIdentityExchangeMove, cpu::Mover>(
        m, "AtomIdentityExchangeMove",
        "Draw uniformly from fixed tag pairs and swap positions and images. "
        "Both atoms must be unbonded or have a single bond of the same type "
        "to a common third atom. Only bonded sites may participate in higher terms. "
        "Each affected term must use distinct owned atoms. Swapping tags must preserve "
        "term types and multiplicities. Only endpoints of angles and proper dihedrals "
        "may participate, and either path may reverse. Improper order is exact. "
        "Identities and topology stay fixed.")
        .def(nb::init<std::vector<std::array<TagInt, 2>>>(), nb::arg("pairs"));
    nb::class_<cpu::mc::ReptationMove, cpu::Mover>(m, "ReptationMove",
                                                   "Slithering-snake proposal on fully flexible linear homopolymers.")
        .def(nb::init<TagPaths, double>(), nb::arg("chains"), nb::arg("bond_sigma"));
    nb::class_<cpu::mc::GeneralizedReptationMove, cpu::Mover>(
        m, "GeneralizedReptationMove",
        "Transfer a terminal bead between equivalent linear chains in a "
        "variable-length ensemble. Supply uniform bonds and optionally one "
        "uniform angle per interior bead. bond_sigma is the Cartesian Gaussian "
        "width in run length units.")
        .def(nb::init<double>(), nb::arg("bond_sigma"));
    nb::class_<cpu::mc::InterchainBridgeMove, cpu::Mover>(
        m, "InterchainBridgeMove",
        "Exchange matched linear homopolymer tails. Mark adjacent P,Q as 1,2 in atoms.group_mask and other beads as 0. "
        "Supply a neighbor list covering search_radius in run lengths. min_exit_angle is the Q-R-T lower bound in "
        "radians.")
        .def(nb::init<double, double>(), nb::arg("search_radius"), nb::arg("min_exit_angle") = 0.)
        .def_prop_ro("search_radius", &cpu::mc::InterchainBridgeMove::neighbor_cutoff,
                     "L-L radius in run length units.")
        .def_prop_ro("min_exit_angle", &cpu::mc::InterchainBridgeMove::min_exit_angle,
                     "Minimum Q-R-T angle in radians.")
        .def_prop_ro(
            "last_proposal",
            [](const cpu::mc::InterchainBridgeMove& move) -> nb::object {
                const auto& p = move.last_proposal();
                if (!p)
                    return nb::none();
                nb::dict result;
                result["tags"] = p->tags;
                result["pairs"] = p->pairs;
                result["forward"] = p->forward;
                result["reverse"] = p->reverse;
                result["old_determinants"] = p->old_determinants;
                result["new_determinants"] = p->new_determinants;
                result["log_ratio"] = p->log_ratio;
                return result;
            },
            "Last proposal in ascending L tag order, including rejections. None for a null attempt.");
    nb::class_<cpu::mc::CBMCMove, cpu::Mover>(m, "CBMCMove",
                                              "Regrow a bonded path after its first tag. Set move_branches=True to "
                                              "translate attached trees.")
        .def(nb::init<TagPaths, int, double, double, bool>(), nb::arg("paths"), nb::arg("trials"),
             nb::arg("bond_sigma"), nb::arg("bias_beta"), nb::arg("move_branches") = false)
        .def_prop_ro(
            "last_proposal",
            [](const cpu::mc::CBMCMove& move) -> nb::object {
                const auto* p = move.last_proposal();
                if (!p)
                    return nb::none();
                nb::dict result;
                result["forward"] = p->forward;
                result["reverse"] = p->reverse;
                result["chosen"] = p->chosen;
                result["log_forward"] = p->log_forward;
                result["log_reverse"] = p->log_reverse;
                result["log_ratio"] = p->log_ratio;
                return result;
            },
            "Last completed proposal statistics including stage-major pool "
            "probabilities, or None on an incomplete attempt.");
    nb::class_<cpu::mc::ExtendedCBMCMove, cpu::mc::CBMCMove>(m, "ExtendedCBMCMove",
                                                             "Regrow a bonded path interior. Endpoints stay fixed. Set "
                                                             "move_branches=True to translate attached trees.")
        .def(nb::init<TagPaths, int, double, double, bool>(), nb::arg("paths"), nb::arg("trials"),
             nb::arg("bond_sigma"), nb::arg("bias_beta"), nb::arg("move_branches") = false);

    nb::class_<cpu::mc::Event>(m, "_Event");
    nb::class_<cpu::mc::EventSelector>(m, "_EventSelector");
    nb::class_<cpu::mc::LinearEventSelector, cpu::mc::EventSelector>(
        m, "LinearEventSelector", "Gillespie direct solver with linear event selection.")
        .def(nb::init<>());
    nb::class_<cpu::mc::StateTransitions, cpu::mc::Event>(
        m, "StateTransitions", "Sparse transition model on integer Frame.meta['kmc_state'] labels.")
        .def(nb::init<const std::vector<cpu::mc::StateTransitions::Edge>&, const std::vector<std::int64_t>&>(),
             nb::arg("transitions"), nb::arg("states") = std::vector<std::int64_t>{},
             "Transitions as (source, destination, rate in 1/ps) tuples. "
             "List isolated state labels in states.");

    nb::class_<McHandle> mc(m, "MC", "Monte Carlo driver for equilibrium trials.");
    mc.def(nb::init<std::uint64_t, const std::optional<std::string>&>(), nb::arg("seed") = 0,
           nb::arg("units") = nb::none())
        .def(nb::init<double, std::uint64_t, const std::optional<std::string>&>(), nb::arg("temperature"),
             nb::arg("seed"), nb::arg("units") = nb::none(), "Construct a driver with the NVT policy.")
        .def(
            "set_nvt",
            [](McHandle& self, double temperature) {
                self.require_configurable_("set_nvt");
                self.driver().set_nvt(temperature);
            },
            nb::arg("temperature"))
        .def(
            "set_semigrand",
            [](McHandle& self, double temperature, double delta_mu) {
                self.require_configurable_("set_semigrand");
                self.driver().set_semigrand(temperature, delta_mu);
            },
            nb::arg("temperature"), nb::arg("delta_mu"),
            "Fixed N, V, T with delta_mu = mu_B - mu_A in run energy units. Use TransmutationMove and LJCut without "
            "tails. Returns physical energy and forces on the Frame.")
        .def(
            "set_npt",
            [](McHandle& self, double temperature, double pressure) {
                self.require_configurable_("set_npt");
                self.driver().set_npt(temperature, pressure);
            },
            nb::arg("temperature"), nb::arg("pressure"))
        .def(
            "set_gcmc",
            [](McHandle& self, double temperature, double mu, double mass) {
                self.require_configurable_("set_gcmc");
                self.driver().set_gcmc(temperature, mu, mass);
            },
            nb::arg("temperature"), nb::arg("mu"), nb::arg("mass"))
        .def(
            "set_wang_landau",
            [](McHandle& self, double lower, double upper, int bins, double initial, double terminal, double flatness,
               BigInt interval, double min_log_growth) {
                self.require_configurable_("set_wang_landau");
                self.driver().set_outcome(
                    cpu::mc::WangLandau{lower, upper, bins, initial, terminal, flatness, interval, min_log_growth});
            },
            nb::arg("lower"), nb::arg("upper"), nb::arg("bins"), nb::arg("initial") = 1., nb::arg("terminal") = 0x1p-16,
            nb::arg("flatness") = 0.8, nb::arg("interval") = 100, nb::arg("min_log_growth") = 0.,
            "Estimate log DOS on [lower, upper) in run energy units with "
            "fixed-volume displacement moves. Halve the log factor from "
            "initial at flat checks every interval trials once mean log DOS "
            "growth in this stage reaches min_log_growth. At or below "
            "terminal, continue sampling with fixed weights.")
        .def_prop_ro(
            "wang_landau_log_dos", [](const McHandle& self) { return self.driver().wang_landau().log_dos(); },
            "Snapshot of log densities up to a common offset.")
        .def_prop_ro(
            "wang_landau_histogram", [](const McHandle& self) { return self.driver().wang_landau().histogram(); },
            "Snapshot of visits since the last refinement.")
        .def_prop_ro(
            "wang_landau_log_factor", [](const McHandle& self) { return self.driver().wang_landau().log_factor(); },
            "Current log modification factor.")
        .def_prop_ro(
            "wang_landau_refinements", [](const McHandle& self) { return self.driver().wang_landau().refinements(); },
            "Completed flat histogram stages.")
        .def_prop_ro(
            "wang_landau_current_bin", [](const McHandle& self) { return self.driver().wang_landau().current_bin(); },
            "Zero-based occupied bin, or -1 before initialization.")
        .def_prop_ro(
            "wang_landau_complete", [](const McHandle& self) { return self.driver().wang_landau().complete(); },
            "True when the density estimate is frozen.")
        .def(
            "current_volume", [](const McHandle& self) { return static_cast<double>(self.driver().current_volume()); },
            "Volume of the current configuration.");
    bind_mc_methods(mc);
    bind_evaluator_setters<true>(mc, "Append a plane-wave evaluator for equilibrium trial energies.");

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    nb::class_<CudaKmcHandle>(m, "_CudaKMC", "CUDA kinetic Monte Carlo for fixed transition tables.")
        .def(nb::init<std::uint64_t, const std::optional<std::string>&>(), nb::arg("seed") = 0,
             nb::arg("units") = nb::none())
        .def_ro("units_style", &CudaKmcHandle::units)
        .def(
            "set_event", [](CudaKmcHandle& h, const cpu::mc::StateTransitions& e) { h.driver.set_event(e); },
            nb::arg("event"), "Upload a StateTransitions graph with rates in inverse ps.")
        .def(
            "set_selector",
            [](CudaKmcHandle& h, const cpu::mc::LinearEventSelector& selector) { h.driver.set_selector(selector); },
            nb::arg("selector"), "Use the direct Gillespie law.")
        .def(
            "run", [](CudaKmcHandle& h, nb::object f, BigInt n) { return h.run({f}, n).front(); }, nb::arg("frame"),
            nb::arg("n_events"), "Advance one chain and return its event count.")
        .def(
            "run_ensemble",
            [](CudaKmcHandle& h, const std::vector<nb::object>& frames, BigInt n) { return h.run(frames, n); },
            nb::arg("frames"), nb::arg("n_events"),
            "Advance independent Frames in fixed lane order and return their "
            "event counts.")
        .def(
            "run_history",
            [](CudaKmcHandle& h, nb::object f, BigInt n) {
                std::vector<ATV::cuda::mc::KMC::Record> trace;
                h.run({f}, n, &trace);
                nb::list out;
                for (auto r : trace)
                    out.append(nb::make_tuple(r.id, r.state, r.wait, r.time));
                return out;
            },
            nb::arg("frame"), nb::arg("n_events"),
            "Advance one chain and return (event ID, destination, wait in ps, "
            "clock in ps) per event.");
#endif

    nb::class_<KmcHandle, McHandle>(m, "KMC", "Continuous-time kinetic Monte Carlo driver.")
        .def(nb::init<std::uint64_t, const std::optional<std::string>&>(), nb::arg("seed") = 0,
             nb::arg("units") = nb::none())
        .def(
            "run", [](KmcHandle& self, const nb::object& frame, BigInt n_events) { return self.run(frame, n_events); },
            nb::arg("frame"), nb::arg("n_events"),
            "Execute up to n_events kinetic events and return the number "
            "executed. "
            "The clock is in Frame.meta['kmc_time_ps'].")
        .def("set_event", &KmcHandle::set_event, nb::arg("event"))
        .def("set_selector", &KmcHandle::set_selector, nb::arg("selector"));
}

#endif // ATV_HAS_MC
