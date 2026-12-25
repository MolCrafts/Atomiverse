#pragma once
#include "../quadratic.h"
namespace {
constexpr std::initializer_list<Case> fr_cases = {
    {"anisotropic", {1, 2, 3}, {6, 5.5, 6}, 0.25, 2},
    {"isotropic", {1, 1, 1}, {6, 5.5, 6}, 1, 1},
    {"stationary", {1, 1, 1}, {5, 5, 5}, 1, 1},
    {"restart", {1, 1, 1}, {6, 5, 5}, 3, 2}};
} // namespace
