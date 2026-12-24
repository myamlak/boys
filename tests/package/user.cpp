#include <boys/boys.hpp>
#include <boys/compiled.hpp>

int main() {
    return boys::Single<0>(0.0) == 1.0 && boys::compiled::Single(0, 0.0) == 1.0 ? 0 : 1;
}
