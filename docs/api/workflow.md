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

::: ATV::IterationStatus

::: ATV::cpu::Criterion

::: ATV::cuda::Criterion

::: ATV::cuda::Criterion::device_policy

::: ATV::cpu::ForceConverged

::: ATV::cpu::AllReplicasConverged

::: ATV::cpu::StopOnNaN

::: ATV::cpu::OutcomePolicy

::: ATV::cpu::Metropolis

::: ATV::cpu::DriverNode

::: ATV::cpu::Component::force_revision

::: ATV::cpu::Component::register_standalone_neighbors

::: ATV::cpu::NeighborConsumer::before_neighbor_wrap

::: ATV::cpu::Component::respa_term

::: ATV::cpu::Component::supports_respa

::: ATV::cuda::Component::respa_term

::: ATV::cuda::Component::supports_respa

## Profiling

What a run records about where its time goes; the model is described on the
[profiling page](../developer/profiling.md).

::: ATV::Driver::enable_profiling

::: ATV::Driver::profile

::: ATV::Profile

::: ATV::ProfileKey

::: ATV::ProfileStat

::: ATV::ProfileCategory

::: ATV::ProfileLevel

::: ATV::parse_profile_level

::: ATV::cpu::Component::profile_category

::: ATV::cuda::Component::profile_category

::: ATV::cpu::reduce_profile

::: ATV::cpu::emit_profile_table
