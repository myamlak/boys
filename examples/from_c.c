/* The library from C. */

#include <boys/boys.h>
#include <stdio.h>

int main(void) {
    double f[5];
    const int code = boys_all_orders(4, 1.5, f);

    if (code != BOYS_OK)
    {
        printf("boys_all_orders returned %d\n", code);
        return 1;
    }

    printf("boys %s with %s: F_4(1.5) = %.16f\n", boys_version(), boys_instruction_set(), f[4]);
    return 0;
}
