# Drivers, plans and stopping rules

The loop node every preset derives from, the plan it runs, and the two policy slots that decide when a run stops and whether an iteration counts.

Rendered from the header comments by the C++ handler of
`molcrafts-zensical-theme`; the [API map](index.md) says which entry point to start from.

::: ATV::cpu::Driver

::: ATV::Driver

::: ATV::Plan

::: ATV::slot_of

::: ATV::slot_count

::: ATV::Verdict

::: ATV::ConvergenceMetrics

::: ATV::meets_force_tolerances

::: ATV::IterationStatus

::: ATV::cuda::Criterion::judged_on_device

::: ATV::cuda::Criterion::judge

::: ATV::cpu::Criterion

::: ATV::cpu::ForceConverged

::: ATV::cpu::AllReplicasConverged

::: ATV::cpu::StopOnNaN

::: ATV::cpu::OutcomePolicy

::: ATV::cpu::Metropolis

::: ATV::cpu::DriverNode

::: ATV::cpu::Component::respa_term

::: ATV::cpu::Component::supports_respa

::: ATV::cuda::Component::respa_term

::: ATV::cuda::Component::supports_respa
