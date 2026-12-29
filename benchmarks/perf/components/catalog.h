/// @file benchmarks/perf/components/catalog.h
/// @brief Every component timed on its own, one row each.
///
/// Included once per backend (catalog_cpu.cpp, catalog_cuda.cu); a row becomes
/// the case `component.<name>-cpu` or `component.<name>-cuda`. To add a
/// component: include its header in both files and write one row,
///
///     ATV_COMPONENT(name, workload, expression that builds it)
///
/// where `backend` in the expression is ATV::cpu or ATV::cuda. host.h chooses
/// the driver around it and the checks. A component only one backend has goes
/// into the file of that backend.
#pragma once

#include "host.h"

#define ATV_COMPONENT(NAME, WORKLOAD, ...)                                                                             \
    ATV_PERF_CASE(s, {"component." NAME ATV_COMPONENT_SUFFIX,                                                          \
                      ::atv_perf::component::ATV_COMPONENT_BACKEND::kBackend,                                          \
                      ::atv_perf::Scope::kernel,                                                                       \
                      #__VA_ARGS__,                                                                                    \
                      {"default"}})                                                                                    \
    {                                                                                                                  \
        ::atv_perf::component::measure<::atv_perf::component::ATV_COMPONENT_BACKEND>(                                  \
            s, ::atv_perf::component::WORKLOAD,                                                                        \
            [] {                                                                                                       \
                namespace backend = ::ATV::ATV_COMPONENT_NAMESPACE;                                                    \
                return __VA_ARGS__;                                                                                    \
            },                                                                                                         \
            [] {                                                                                                       \
                namespace backend = ::ATV::cpu;                                                                        \
                return __VA_ARGS__;                                                                                    \
            });                                                                                                        \
    }                                                                                                                  \
    static_assert(true)

// Pair terms
ATV_COMPONENT("pair.lj-cut", kLattice, backend::PairLJCut{1, 1, 2.5});
ATV_COMPONENT("pair.lj-soft", kLattice, backend::PairLJSoft{1, 1, 3});
ATV_COMPONENT("pair.wca", kLattice, backend::PairWCA{1, 1});
ATV_COMPONENT("pair.yukawa", kLattice, backend::PairYukawa{2, 0.8, 3});
ATV_COMPONENT("pair.buck", kLattice, backend::PairBuck{100, 0.25, 1, 3});
ATV_COMPONENT("pair.morse", kLattice, backend::PairMorse{1.5, 2, 1.1, 3});
ATV_COMPONENT("pair.coul-soft", kLattice, backend::PairCoulSoft{3, 1});
ATV_COMPONENT("pair.coul-dsf", kLattice, backend::PairCoulDSF{0.32, 3});
ATV_COMPONENT("pair.coul-wolf", kNoGradientLattice, backend::PairCoulWolf{0.32, 3});
ATV_COMPONENT("pair.dpd", kNoGradientLattice, backend::PairDpd{25, 4.5, 1, 2.5, 1e-5, 37291});

// Bonded terms
ATV_COMPONENT("bond.harmonic", kLattice, backend::BondHarmonic{{30.}, {1.}});
ATV_COMPONENT("bond.fene", kLattice, backend::BondFene{{30.}, {1.5}});

// Integrators
ATV_COMPONENT("integrator.velocity-verlet", kLiquid, backend::md::VelocityVerlet{0.002});
ATV_COMPONENT("integrator.nve-limit", kLiquid, backend::md::NVELimit{0.002, 0.1});
ATV_COMPONENT("integrator.brownian", kLiquid, backend::md::Brownian{1e-5, 1.0, 1.0, 5});

// Thermostats
ATV_COMPONENT("thermostat.nose-hoover", kLiquid, backend::md::NoseHoover{1.0, 0.2, 0.002});
ATV_COMPONENT("thermostat.langevin", kLiquid, backend::md::FixLangevin{1.0, 1.0, 0.2, 0.002, 5});
ATV_COMPONENT("thermostat.csvr", kLiquid, backend::md::FixCSVR{1.0, 0.2, 0.002, 5});

// Optimizers. The step suits CUDA, where CG and L-BFGS take it as it is; the CPU searches along the line.
ATV_COMPONENT("optimizer.fire", kCrystal, backend::minimizer::FIRE{});
ATV_COMPONENT("optimizer.cg", kCrystal, backend::minimizer::CG{1e-4});
ATV_COMPONENT("optimizer.lbfgs", kCrystal, backend::minimizer::LBFGS{5, 1e-4});
