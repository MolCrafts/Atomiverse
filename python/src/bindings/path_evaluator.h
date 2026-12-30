#pragma once

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "evaluator_setters.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "path_handle.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::python
{

/// Forces from a Python function that fills meta["energy"] and atoms fx, fy,
/// fz of a copy of the input Frame at the requested positions. A meta["stress"]
/// is optional. The function may not reorder, replace or move the atoms, because
/// its forces return row by row.
class PythonEvaluator final : public cpu::Potential
{
  public:
    /// The handle owns the function and @p input, the Frame of the present run.
    PythonEvaluator(const nb::callable& function, const nb::object& input) : function_(&function), input_(&input) {}
    [[nodiscard]] std::string name() const override { return "python_evaluator"; }

    void build(const cpu::BuildContext& ctx) override
    {
        missing_.assign(ctx.frame.nlocal(), std::numeric_limits<double>::quiet_NaN());
        column_.resize(missing_.size());
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        nb::gil_scoped_acquire acquire;
        auto& f = ctx.frame;
        const size_t n = f.nlocal();
        nb::object copy = input_->attr("copy")();
        auto ref = borrow_molpy_frame(copy);
        if (n != missing_.size())
            throw std::invalid_argument("The evaluator atom count changed");
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            std::copy_n(f.span(key).data(), n, column_.begin());
            molrs::frame_set_column_f64(*ref, key.block, key.key, {column_.data(), n});
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            molrs::frame_set_column_f64(*ref, key.block, key.key, {missing_.data(), n});
        nb::object meta = copy.attr("meta");
        meta["energy"] = std::numeric_limits<double>::quiet_NaN();
        if (nb::cast<bool>(meta.attr("__contains__")("stress")))
            meta.attr("__delitem__")("stress");
        (*function_)(copy);
        // The callback can replace columns. Borrow only after it returns and
        // keep the current view alive until the next read. The bridge still
        // handles other layouts, missing fields and dtype errors.
        nb::object atoms;
        if (copy.type().is(nb::module_::import_("molpy").attr("Frame")) && molrs::frame_has_block(*ref, "atoms"))
            atoms = copy["atoms"];
        nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> view;
        ::rust::Vec<double> owned;
        const auto read = [&](const char* key) -> std::span<const double> {
            if (atoms.is_valid() && nb::cast<bool>(atoms.attr("__contains__")(key)) &&
                nb::try_cast(atoms[key], view, false))
                return {view.data(), view.size()};
            owned = molrs::frame_column_f64(*ref, "atoms", key);
            return {owned.data(), owned.size()};
        };
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            if (!std::ranges::equal(read(key.key), std::span(f.span(key).data(), n)))
                throw std::invalid_argument("The evaluator moved atoms");
        }
        require_same_identity(*ref);
        meta = copy.attr("meta");
        if (!nb::object(meta.attr("get")("units_style"))
                 .equal(nb::object(input_->attr("meta").attr("get")("units_style"))))
            throw std::invalid_argument("The evaluator changed meta['units_style']");
        const auto energy = nb::cast<double>(meta["energy"]);
        if (!std::isfinite(energy))
            throw std::invalid_argument("The evaluator must set a finite energy in meta['energy']");
        f.meta.get(kEnergy) += energy;
        if (nb::cast<bool>(meta.attr("__contains__")("stress")))
        {
            const auto stress = nb::cast<MetaF64x6>(meta["stress"]);
            auto& total = f.meta.get(kStress);
            for (size_t i = 0; i < stress.size(); ++i)
                total[i] += stress[i];
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            const auto values = read(key.key);
            if (values.size() != n || !std::ranges::all_of(values, [](double v) { return std::isfinite(v); }))
                throw std::invalid_argument("The evaluator must set finite forces atoms fx, fy, fz");
            auto* out = f.span(key).data();
            for (size_t i = 0; i < n; ++i)
                out[i] += values[i];
        }
    }

  private:
    void require_same_identity(const molrs::FrameRef& result) const
    {
        const auto input = borrow_molpy_frame(*input_);
        const auto changed = [&](const char* key, auto read) {
            const bool present = has_molpy_column(*input, "atoms", key);
            return present != has_molpy_column(result, "atoms", key) ||
                   (present && !std::ranges::equal(read(*input, "atoms", key), read(result, "atoms", key)));
        };
        const auto i32 = [](const auto&... args) { return molrs::frame_column_i32(args...); };
        const auto u64 = [](const auto&... args) { return molrs::frame_column_u64(args...); };
        if (changed("tag", i32) || changed("type_id", u64) || changed("atomic_number", u64))
            throw std::invalid_argument("The evaluator changed atom identities or their order");
    }

    const nb::callable* function_;
    const nb::object* input_;
    std::vector<double> missing_, column_;
};

template <class Handle>
void bind_path_evaluators(nb::class_<Handle>& cls)
{
    bind_evaluator_setters<true>(cls, "Append plane-wave DFT, solved once per geometry.");
    cls.def(
           "set_evaluator",
           [](Handle& self, const nb::callable& function) {
               self.require_idle();
               self.method.set_evaluator(PythonEvaluator{self.functions.emplace_back(function), self.prototype});
           },
           nb::arg("function"),
           "Append a function that fills meta['energy'], atoms fx, fy, fz and "
           "optionally meta['stress'] of the Frame it is given, a new copy on "
           "every call.")
        .def(
            "set_neighbor",
            [](Handle& self, const cpu::task::NeighborListParams& p) {
                self.require_idle();
                self.method.set_neighbor(cpu::NeighborList<>{p.cutoff, p.skin});
            },
            nb::arg("comp"), "Install the neighbor list of the pair evaluators.");
}

} // namespace ATV::python
