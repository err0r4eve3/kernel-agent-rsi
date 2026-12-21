#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    fprintf(stderr, "check failed: max_abs_err=2.390000 at idx=0 (broken kernel skipped work)\n");
    return 1;
}
