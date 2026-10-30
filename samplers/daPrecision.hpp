#pragma once

#include <cstddef>
#include <limits>
#include <ostream>

#ifndef DA_MASS_DOUBLE
#define DA_MASS_DOUBLE 1
#endif

#if DA_MASS_DOUBLE != 0 && DA_MASS_DOUBLE != 1
#error DA_MASS_DOUBLE must be 0 or 1
#endif

namespace da_precision {

#if DA_MASS_DOUBLE
using Mass = double;
inline constexpr const char* name = "double";
#else
using Mass = long double;
inline constexpr const char* name = "extended";
#endif

inline void write_build_info(std::ostream& output) {
    output << "{\"schema\":\"da_build_info_v1\",\"da_mass_precision\":\"" << name
           << "\",\"da_mass_digits\":" << std::numeric_limits<Mass>::digits
           << ",\"da_mass_bytes\":" << sizeof(Mass)
           << ",\"da_rng_dispatch\":\"static\"}\n";
}

}
