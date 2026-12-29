#include "atomiverse/cpu/scf/gks.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/gks.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf
{
namespace
{
using ATV::scf::Phase;
using internal::GksCycle;

class Stage : public cpu::Component
{
  public:
    Stage(const std::unique_ptr<GksCycle>& cycle, const char* label, void (GksCycle::*operation)() = nullptr)
        : cycle_(cycle), label_(label), operation_(operation)
    {
    }
    [[nodiscard]] std::string name() const override { return label_; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (!cycle_)
        {
            throw std::logic_error("GKS: missing SCF workspace");
        }
        if (operation_)
        {
            ((*cycle_).*operation_)();
            return;
        }
        auto& metrics = *ctx.runtime.loop.metrics;
        metrics.energy = cycle_->result().energy * units::kHartreeInEv;
        metrics.energy_change = cycle_->delta() * units::kHartreeInEv;
        metrics.residual = cycle_->gradient();
    }

  private:
    const std::unique_ptr<GksCycle>& cycle_;
    const char* label_;
    void (GksCycle::*operation_)();
};

class SpinorConverged : public cpu::Criterion
{
  public:
    explicit SpinorConverged(double tol) : threshold_(tol * units::kHartreeInEv) {}
    [[nodiscard]] std::string name() const override { return "gks_converged"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& state) override
    {
        return state.metrics.energy_change < threshold_ && state.metrics.residual < 1e-8 ? Verdict::Converged
                                                                                         : Verdict::Continue;
    }

  private:
    double threshold_;
};
} // namespace

struct GKS::Loop
{
    explicit Loop(double tol) : criterion(tol) {}
    std::unique_ptr<GksCycle> cycle;
    std::optional<linalg::CplxMatrix> seed;
    std::optional<internal::GksResult> last;
    Stage fock{cycle, "gks_fock", &GksCycle::fock};
    Stage mix{cycle, "gks_mix", &GksCycle::mix};
    Stage diag{cycle, "gks_diagonalize", &GksCycle::diagonalize};
    Stage density{cycle, "gks_density", &GksCycle::density};
    Stage check{cycle, "gks_check"};
    SpinorConverged criterion;
    [[nodiscard]] const internal::GksResult& result() const
    {
        if (!last)
        {
            throw std::logic_error("GKS: evaluate a density before reading results");
        }
        return *last;
    }
};

GKS::GKS(BasisSet basis, int charge, double tol, int max_iter)
    : basis_(basis), charge_(charge), tol_(tol), max_iter_(max_iter), loop_(std::make_unique<Loop>(tol))
{
    if (!(tol > 0) || !std::isfinite(tol) || max_iter < 1)
    {
        throw std::invalid_argument("GKS: tol must be positive and finite and max_iter at least one");
    }
    on(Phase::fock).add_ref(loop_->fock);
    on(Phase::mix).add_ref(loop_->mix);
    on(Phase::diagonalize).add_ref(loop_->diag);
    on(Phase::density).add_ref(loop_->density);
    on(Phase::check).add_ref(loop_->check);
    add_criterion_ref(loop_->criterion);
    set_serial_on_replica();
    build();
}

// NOLINTNEXTLINE(bugprone-exception-escape): a running driver cannot be destroyed
GKS::~GKS() { shutdown(); }
// NOLINTNEXTLINE(bugprone-exception-escape): a runtime-bound driver cannot be moved
GKS::GKS(GKS&&) noexcept = default;

void GKS::set_initial_density(const linalg::CplxMatrix& density)
{
    const auto n = density.shape()[0];
    if (n == 0 || n % 2 != 0 || n != density.shape()[1])
    {
        throw std::invalid_argument("GKS: expected a square even-dimensional density");
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            if (!std::isfinite(std::abs(density(i, j))) || std::abs(density(i, j) - std::conj(density(j, i))) > 1e-12)
            {
                throw std::invalid_argument("GKS: expected a finite Hermitian density");
            }
        }
    }
    loop_->seed = density;
    loop_->last.reset();
    mutable_outer_status().reset();
}

const linalg::CplxMatrix& GKS::density() const { return loop_->result().density; }
const linalg::CplxMatrix& GKS::vxc() const { return loop_->result().vxc; }
const linalg::CplxMatrix& GKS::veff() const { return loop_->result().veff; }
double GKS::exc_ha() const { return loop_->result().exc; }

double GKS::calc_fixed_energy(const Frame& frame)
{
    loop_->last.reset();
    mutable_outer_status().reset();
    if (!loop_->seed)
    {
        throw std::invalid_argument("GKS: call set_initial_density before calc_fixed_energy");
    }
    Frame native = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : frame;
    const cpu::internal::OpenPositions open(native);
    GksCycle cycle(native, basis_, charge_, &*loop_->seed);
    cycle.fock();
    loop_->last = cycle.take_result();
    return loop_->last->energy;
}

ATV::electronic::EnergyResult GKS::solve(Frame& frame, cpu::Context* parent, int cap)
{
    loop_->last.reset();
    mutable_outer_status().reset();
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            if (!parent)
            {
                return solve(native, nullptr, cap);
            }
            Runtime::ScopedFrame binding(*parent->exec.runtime, native);
            return solve(native, parent, cap);
        });
    }
    const cpu::internal::OpenPositions open(frame);
    loop_->cycle = std::make_unique<GksCycle>(frame, basis_, charge_, loop_->seed ? &*loop_->seed : nullptr);
    const ATV::detail::ScopeExit release([this] { loop_->cycle.reset(); });
    loop_->cycle->prepare_scf();
    int steps = 0;
    if (parent)
    {
        steps = static_cast<int>(run_nested(*parent, frame, cap));
    }
    else
    {
        setup_pass(frame);
        const ATV::detail::ScopeExit end([this] { teardown_pass(); });
        for (int i = 0; i < cap; ++i)
        {
            mutable_outer_status().reset();
            step_once(i);
            ++steps;
            if (poll_criteria_(i) != Verdict::Continue)
            {
                break;
            }
        }
    }
    if (!converged())
    {
        throw std::runtime_error("GKS: SCF did not converge in " + std::to_string(cap) + " iterations");
    }
    loop_->last = loop_->cycle->take_result();
    const double ev = loop_->last->energy * units::kHartreeInEv;
    if (parent)
    {
        frame.meta.get(kEnergy) += ev;
        frame.meta.get(kEnergyElectronic) += ev;
    }
    else
    {
        frame.meta.get(kEnergy) = ev;
        frame.meta.get(kEnergyElectronic) = ev;
    }
    return {loop_->last->energy, true, steps};
}

ATV::electronic::EnergyResult GKS::calc_energy(Frame& frame) { return solve(frame, nullptr, max_iter_); }

BigInt GKS::run_nested_erased(cpu::Context& ctx, Frame& frame, BigInt budget)
{
    if (!ctx.exec.runtime)
    {
        throw std::runtime_error("GKS: nested evaluation requires a Runtime");
    }
    return solve(frame, &ctx, budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter_).iterations;
}

GradientResult GKS::calc_forces(Frame& /*frame*/)
{
    throw std::runtime_error("GKS: analytic nuclear forces are unavailable");
}
} // namespace ATV::cpu::scf
