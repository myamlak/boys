#include <boys/accuracy.hpp>
#include <boys/all_options.hpp>
#include <boys/boys.hpp>
#include <boys/checked.hpp>
#include <boys/compiled.hpp>
#include <boys/every_option.hpp>
#include <boys/own_method.hpp>
#include <boys/reference.hpp>
#include <type_traits>

#if defined(BOYS_EXPECT_OWN_DEFAULTS)
// The library was installed with tests/boys_own_defaults.hpp.
static_assert(
    !std::is_same_v<boys::DefaultOption<boys::Target::kCpu, double, boys::Call::kAllN>::Type,
                    boys::FunctionTable>);
#endif

int main() {
    return boys::Single<0>(0.0) == 1.0 && boys::compiled::Single(0, 0.0) == 1.0 ? 0 : 1;
}
