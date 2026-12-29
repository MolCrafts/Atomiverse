#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <deque>
#include <nanobind/nanobind.h>
#include <stdexcept>
#include <utility>

namespace ATV::python
{
namespace nb = nanobind;

/// A path method that owns its evaluator slots, with the setters that
/// bind_evaluator_setters asks of a handle.
template <class Method>
struct PathHandle
{
    Method method;
    nb::object prototype;               ///< Copy of the input Frame of the last run.
    std::deque<nb::callable> functions; ///< Borrowed by mounted evaluators.
    bool running = false;

    template <class... Args>
    explicit PathHandle(Args... args) : method(std::move(args)...)
    {
    }
    PathHandle(const PathHandle&) = delete;
    PathHandle& operator=(const PathHandle&) = delete;
    ~PathHandle() = default;

    void require_idle() const
    {
        if (running)
            throw std::runtime_error("The path method is already running");
    }
    struct Running
    {
        bool& flag;
        explicit Running(bool& f) : flag(f) { flag = true; }
        ~Running() { flag = false; }
        Running(const Running&) = delete;
        Running& operator=(const Running&) = delete;
    };

    template <class Params, class Evaluator>
    void set_categorical(const char* /*unused*/, const Params& /*unused*/, Evaluator evaluator)
    {
        require_idle();
        method.set_evaluator(std::move(evaluator));
    }
    template <class Evaluator>
    void set_local_evaluator(Evaluator& evaluator, const char* /*unused*/)
    {
        require_idle();
        method.set_evaluator_ref(evaluator);
    }
    template <class Evaluator>
    void set_unmirrored_evaluator(Evaluator evaluator, const char* /*unused*/, bool /*unused*/)
    {
        require_idle();
        method.set_evaluator(std::move(evaluator));
    }
    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(prototype.ptr());
        for (const auto& function : functions)
            Py_VISIT(function.ptr());
        return 0;
    }
    void clear()
    {
        prototype.reset();
        for (auto& function : functions)
            function.reset();
    }
    /// A Frame of the band with the input-only fields of the prototype.
    [[nodiscard]] nb::object export_frame(const cpu::Frame& f) const
    {
        auto copy = prototype.attr("copy")();
        cpu::to_molpy(f, *borrow_molpy_frame(copy));
        return copy;
    }
};

/// A function can close over the method that calls it, and a function of a
/// module always does. These slots show both references to Python's cycle
/// collector.
template <class Handle>
PyType_Slot* path_gc_slots()
{
    static PyType_Slot slots[] = {
        {Py_tp_traverse, reinterpret_cast<void*>(+[](PyObject* self, visitproc visit, void* arg) {
             // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast): the cast is inside the CPython macro.
             Py_VISIT(Py_TYPE(self));
             return nb::inst_ready(self) ? nb::inst_ptr<Handle>(self)->traverse(visit, arg) : 0;
         })},
        {Py_tp_clear, reinterpret_cast<void*>(+[](PyObject* self) {
             if (nb::inst_ready(self))
                 nb::inst_ptr<Handle>(self)->clear();
             return 0;
         })},
        {0, nullptr}};
    return slots;
}

} // namespace ATV::python
