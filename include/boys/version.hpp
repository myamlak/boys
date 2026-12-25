#pragma once

/// \file
/// The version of the library. CMakeLists.txt reads it from here.

namespace boys {

inline constexpr int kVersionMajor = 6; ///< changes when a program may have to be changed
inline constexpr int kVersionMinor = 0; ///< changes when a call or an option is added
inline constexpr int kVersionPatch = 1; ///< changes with every other release

/// The version as text.
inline constexpr const char* kVersion = "6.0.1";

} // namespace boys
