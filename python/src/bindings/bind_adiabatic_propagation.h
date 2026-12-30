#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"
#include "owned_buffer.h"
#include "path_handle.h"
#include "scf_headers.h"

#include <nanobind/stl/complex.h>
#include <nanobind/stl/vector.h>

namespace ATV::python
{
class AdiabaticHandle
{
    using Propagation = cpu::scf::AdiabaticPropagation;
    using CIS = cpu::scf::TDA<cpu::scf::RHF>;
    using Complex = std::complex<double>;
    using Array = nb::ndarray<nb::numpy, Complex, nb::ndim<2>>;

  public:
    AdiabaticHandle(nb::object evaluator, std::vector<Complex> initial)
        : evaluator_(std::move(evaluator)), method_(std::move(initial))
    {
        if (!nb::isinstance<CIS>(evaluator_) && !PyCallable_Check(evaluator_.ptr()))
        {
            throw std::invalid_argument("Supply TDA(RHF) or a callable electronic model");
        }
    }

    [[nodiscard]] nb::object evaluator() const { return evaluator_; }

    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(evaluator_.ptr());
        return 0;
    }
    void clear() { evaluator_.reset(); }

    [[nodiscard]] auto initial_amplitudes() const
    {
        const auto values = method_.initial_amplitudes();
        return to_owned_array<nb::ndarray<nb::numpy, Complex, nb::ndim<1>>>(values, {values.size()});
    }

    [[nodiscard]] Array run(const std::vector<nb::object>& inputs, const std::vector<double>& times) const
    {
        std::vector<cpu::Frame> frames;
        frames.reserve(inputs.size());
        for (const auto& input : inputs)
        {
            auto ref = borrow_molpy_frame(input);
            frames.push_back(cpu::from_molpy(*ref));
        }
        Propagation::Evaluator evaluator = Propagation::Model([&](const cpu::Frame& frame) {
            nb::gil_scoped_acquire acquire;
            const auto index = static_cast<size_t>(&frame - frames.data());
            const auto result = evaluator_(inputs.at(index).attr("copy")());
            if (!nb::isinstance<nb::tuple>(result) || nb::len(result) != 3)
            {
                throw std::invalid_argument("Return (energy_eV, tau_per_fs, state_columns)");
            }
            auto values = nb::borrow<nb::tuple>(result);
            for (auto value : values)
            {
                if (nb::hasattr(value, "dtype") && nb::str(value.attr("dtype").attr("kind")).equal(nb::str("c")))
                {
                    throw std::invalid_argument("Supply real model arrays");
                }
            }
            return std::tuple{nb::cast<std::vector<double>>(values[0]), matrix(values[1]), matrix(values[2])};
        });
        if (nb::isinstance<CIS>(evaluator_))
        {
            evaluator = std::cref(nb::cast<const CIS&>(evaluator_));
        }
        cpu::linalg::CplxMatrix c;
        {
            nb::gil_scoped_release release;
            c = method_.run(frames, times, evaluator);
        }
        return to_owned_array<Array, Complex>({c.data(), c.size()}, {c.shape()[0], c.shape()[1]});
    }

  private:
    static cpu::scf::RealMatrix matrix(nb::handle obj)
    {
        const auto rows = nb::cast<std::vector<std::vector<double>>>(obj);
        if (rows.empty())
        {
            throw std::invalid_argument("Expected a nonempty real matrix");
        }
        auto out = cpu::scf::RealMatrix::from_shape({rows.size(), rows.front().size()});
        for (size_t i = 0; i < rows.size(); ++i)
        {
            if (rows[i].size() != out.shape()[1])
            {
                throw std::invalid_argument("Expected a rectangular real matrix");
            }
            for (size_t j = 0; j < rows[i].size(); ++j)
            {
                out(i, j) = rows[i][j];
            }
        }
        return out;
    }
    nb::object evaluator_;
    Propagation method_;
};

inline void bind_adiabatic_propagation(nb::module_& m)
{
    nb::class_<AdiabaticHandle>(m, "AdiabaticPropagation", nb::type_slots(path_gc_slots<AdiabaticHandle>()),
                                "Coherent propagation on a prescribed path. Supply TDA(RHF) for isolated excited "
                                "singlets or a callable returning (energies [eV], skew coupling [1/fs], real "
                                "orthonormal state columns in a fixed basis) for a Frame copy. The normalized "
                                "initial amplitudes define the first sample's state order and phases.")
        .def(nb::init<nb::object, std::vector<std::complex<double>>>(), nb::arg("evaluator"),
             nb::arg("initial_amplitudes"))
        .def_prop_ro("evaluator", &AdiabaticHandle::evaluator,
                     "The propagator keeps the solver or callable alive. Python can collect unreachable "
                     "cycles when the callable's owner also holds the propagator.")
        .def_prop_ro("initial_amplitudes", &AdiabaticHandle::initial_amplitudes, nb::rv_policy::move,
                     "An independent complex array of the normalized starting amplitudes.")
        .def("run", &AdiabaticHandle::run, nb::arg("frames"), nb::arg("times_fs"),
             "Return owned complex amplitudes (samples, states), starting fresh. Supply "
             "ordered atoms with atomic_number and vx, vy, vz in Frame units and increasing "
             "times in fs. Each root needs one absolute overlap above 0.8. No nuclear updates.");
}
} // namespace ATV::python
