/// @brief Pressure control in a liquid.
#include "../case_cpu.h"
#include "atomiverse/cpu/dynamics/barostat.h"

namespace
{
ATV_COMPONENT("barostat.berendsen", kLiquid, backend::md::Barostat{1.0, 1.0, 0.002});
} // namespace
