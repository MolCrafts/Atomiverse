/// @brief Parameter mirrors shared by the local Evaluate and MD bindings.
#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/task/task_spec.h"
#include <memory>
#include <nanobind/nanobind.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ATV::python
{

// Handles own these before their drivers, so borrowed pairs survive teardown.
// The Python parameter mirror can outlive the handle without retaining it.
struct SoftAttachment
{
    enum class State
    {
        stale,
        busy,
        ready
    };
    State state = State::stale;
    virtual ~SoftAttachment() = default;
    virtual void set_lambda(double value) = 0;
    [[nodiscard]] virtual double derivative() const = 0;
};

template <class Pair>
struct MountedSoft final : SoftAttachment
{
    Pair pair;
    template <class... Args>
    explicit MountedSoft(Args... args) : pair(args...)
    {
    }
    void set_lambda(double value) override { pair.set_lambda(value); }
    [[nodiscard]] double derivative() const override { return pair.dU_dlambda(); }
};

struct SoftTerms
{
    std::vector<std::shared_ptr<SoftAttachment>> attachments;
    bool running = false;
};

// All transitions occur under the GIL, including unwind after native failure.
struct SoftRun
{
    SoftTerms& terms;
    bool success = false;
    explicit SoftRun(SoftTerms& mounted);
    ~SoftRun();
    SoftRun(const SoftRun&) = delete;
    SoftRun& operator=(const SoftRun&) = delete;
    SoftRun(SoftRun&&) = delete;
    SoftRun& operator=(SoftRun&&) = delete;
};

struct SoftParams
{
    const char* style;
    double power, coupling = 0;
    bool cross_only;
    std::weak_ptr<SoftAttachment> mounted;

    SoftParams(const char* name, double p, double value, bool cross) : style(name), power(p), cross_only(cross)
    {
        set_lambda(value);
    }

    void set_lambda(double value)
    {
        potentials::internal::checked_coupling(style, value, power);
        if (auto term = mounted.lock())
        {
            if (term->state == SoftAttachment::State::busy)
                throw std::runtime_error("cannot change lambda during a run");
            if (value != coupling)
            {
                term->set_lambda(value);
                term->state = SoftAttachment::State::stale;
            }
        }
        coupling = value;
    }

    [[nodiscard]] double derivative() const
    {
        auto term = mounted.lock();
        if (!term || term->state != SoftAttachment::State::ready)
            throw std::runtime_error("dU_dlambda requires a successful run at the current lambda");
        return term->derivative();
    }
};

struct LJSoftParams : SoftParams
{
    double epsilon, sigma, cutoff, alpha;
    LJSoftParams(double e, double s, double rc, double a, double p, double value, bool cross)
        : SoftParams("PairLJSoft", p, value, cross), epsilon(e), sigma(s), cutoff(rc), alpha(a)
    {
    }
};
struct CoulSoftParams : SoftParams
{
    double cutoff, sigma_c, alpha;
    CoulSoftParams(double rc, double s, double a, double p, double value, bool cross)
        : SoftParams("PairCoulSoft", p, value, cross), cutoff(rc), sigma_c(s), alpha(a)
    {
    }
};

template <class LJ, class Coul, class Handle, class Install>
void bind_soft_pairs(nanobind::class_<Handle>& cls, Install install)
{
    auto bind = [&]<class Pair, class Params> {
        cls.def(
            "set_evaluator",
            [install](Handle& self, Params& p) {
                if (self.soft_terms.running)
                    throw std::runtime_error("cannot attach a soft pair during a run");
                if (!p.mounted.expired())
                    throw std::runtime_error("soft pair already attached to a driver");
                std::shared_ptr<MountedSoft<Pair>> term;
                constexpr bool coulomb = std::is_same_v<Params, CoulSoftParams>;
                auto mount = [&](auto... args) {
                    if constexpr (requires(const Pair& pair) { pair.cross_only(); })
                    {
                        return std::make_shared<MountedSoft<Pair>>(args..., p.cross_only);
                    }
                    else
                    {
                        if (p.cross_only)
                            throw std::invalid_argument("cross_only requires a backend supporting group selection");
                        return std::make_shared<MountedSoft<Pair>>(args...);
                    }
                };
                if constexpr (coulomb)
                {
                    term = mount(p.cutoff, p.sigma_c, p.alpha, p.power);
                }
                else
                {
                    term = mount(p.epsilon, p.sigma, p.cutoff, p.alpha, p.power);
                }
                term->pair.set_lambda(p.coupling);
                auto& attachments = self.soft_terms.attachments;
                attachments.reserve(attachments.size() + 1);
                install(self, term->pair, coulomb);
                attachments.push_back(term);
                p.mounted = term;
            },
            nanobind::arg("evaluator"));
    };
    bind.template operator()<LJ, LJSoftParams>();
    bind.template operator()<Coul, CoulSoftParams>();
}

// CPU MD has its own mirrored setters for launcher replay. Local drivers
// instead accept these same mirrors through overloaded set_evaluator.
template <class WCA, class Yukawa, class Buck, class Morse, class Dpd, class Handle, class Install>
void bind_radial_pairs(nanobind::class_<Handle>& cls, Install install)
{
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairWcaParams& p) { install(self, WCA{p.epsilon, p.sigma}); },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairYukawaParams& p) {
            install(self, Yukawa{p.A, p.kappa, p.cutoff});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairBuckParams& p) { install(self, Buck{p.A, p.rho, p.C, p.cutoff}); },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairMorseParams& p) {
            install(self, Morse{p.D, p.alpha, p.r0, p.cutoff});
        },
        nanobind::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [install](Handle& self, const cpu::task::PairDpdParams& p) {
            install(self, Dpd{p.a, p.gamma, p.temperature, p.cutoff, p.dt, p.seed});
        },
        nanobind::arg("evaluator"));
}
} // namespace ATV::python
