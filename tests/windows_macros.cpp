/// \file
/// The headers of the library after <windows.h>, which defines some common names as macros.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#define near
#define far
#define small char
#define interface struct
#define IN
#define OUT
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

#include "boys/accuracy.hpp"
#include "boys/all_options.hpp"
#include "boys/boys.h"
#include "boys/boys.hpp"
#include "boys/checked.hpp"
#include "boys/compiled.hpp"
#include "boys/device.hpp"
#include "boys/every_option.hpp"
#include "boys/own_method.hpp"

int main() {
    double f[3];
    boys::AllOrders<2>(0.0, f);
    return f[0] == 1.0 ? 0 : 1; // F_0(0) = 1
}
