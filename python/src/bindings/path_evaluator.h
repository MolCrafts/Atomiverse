#pragma once

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "evaluator_setters.h"
#include "molpy_frame_bridge.h"
#include "path_handle.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace ATV::python {

/// Forces from a Python function that fills meta["energy"] and atoms fx, fy,
/// fz of a copy of the input Frame at the requested positions.
class PythonEvaluator final : public cpu::Potential {
  public:
    /// The handle owns the function and @p input, the Frame of the present run.
    PythonEvaluator(const nb::callable& function, const nb::object& input)
        : function_(&function), input_(&input) {}
    std::string name() const override { return "python_evaluator"; }

    void launch(const cpu::LaunchContext& ctx) override {
        nb::gil_scoped_acquire acquire;
        auto& f = ctx.frame;
        const size_t n = f.nlocal();
        nb::object copy = input_->attr("copy")();
        auto ref = borrow_molpy_frame(copy);
        const std::vector<double> missing(
            n, std::numeric_limits<double>::quiet_NaN());
        std::vector<double> column(n);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            std::copy_n(f.span(key).data(), n, column.begin());
            molrs::frame_set_column_f64(*ref, key.block, key.key,
                                        {column.data(), n});
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            molrs::frame_set_column_f64(*ref, key.block, key.key,
                                        {missing.data(), n});
        copy.attr("meta")["energy"] = missing[0];
        (*function_)(copy);
        const double energy = nb::cast<double>(copy.attr("meta")["energy"]);
        if (std::isnan(energy))
            throw std::invalid_argument(
                "The evaluator must set a finite meta['energy']");
        f.meta.get(kEnergy) += energy;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
            const auto values =
                molrs::frame_column_f64(*ref, key.block, key.key);
            if (values.size() != n || std::ranges::any_of(values, [](double v) {
                    return std::isnan(v);
                }))
                throw std::invalid_argument(
                    "The evaluator must set finite forces atoms fx, fy, fz");
            auto out = f.span(key);
            for (size_t i = 0; i < n; ++i)
                out[i] += values[i];
        }
    }

  private:
    const nb::callable* function_;
    const nb::object* input_;
};

template <class Handle>
void bind_path_evaluators(nb::class_<Handle>& cls) {
    bind_evaluator_setters<true>(
        cls, "Append plane-wave DFT, solved once per geometry.");
    cls.def(
           "set_evaluator",
           [](Handle& self, nb::callable function) {
               self.require_idle();
               self.method.set_evaluator(PythonEvaluator{
                   self.functions.emplace_back(function), self.prototype});
           },
           nb::arg("function"),
           "Append a function that fills meta['energy'] and atoms fx, fy, fz "
           "of the Frame it is given.")
        .def(
            "set_neighbor",
            [](Handle& self, const cpu::task::NeighborListParams& p) {
                self.require_idle();
                self.method.set_neighbor(
                    cpu::md::NeighborList<>{p.cutoff, p.skin});
            },
            nb::arg("comp"),
            "Install the neighbor list of the pair evaluators.");
}

} // namespace ATV::python
