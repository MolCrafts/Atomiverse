#include "ts.h"
namespace {
using namespace atv_perf;
ATV_PERF_CASE(s, {"pw.si-ts-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "CPU plane-wave PBE with TS on diamond silicon",
                  {"pbe-ts"},
                  0.03,
                  1e-3}) {
    pw_si::measure_ts<ATV::cpu::pw::PW>(s, "pw.si-ts-cpu");
}
} // namespace
