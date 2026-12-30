/// @brief Minimization methods.
#include "../case_cpu.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/sd.h"

namespace
{
ATV_COMPONENT("optimizer.cg-fletcher-reeves", kCrystal,
              backend::minimizer::CG{0.01, ATV::minimizer::CGFormula::FletcherReeves});
ATV_COMPONENT("optimizer.steepest-descent", kCrystal, backend::minimizer::SteepestDescent{1e-4, 0.05});
} // namespace
