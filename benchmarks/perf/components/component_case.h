/// @brief Register a component using the backend selected by the including source.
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
