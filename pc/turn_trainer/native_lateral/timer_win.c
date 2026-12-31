/* The only clock_gettime call in acados is CLOCK_MONOTONIC. Use the native
 * Windows clock for that measurement without adding a pthread dependency. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <time.h>

int __wrap_clock_gettime(int id, struct timespec *v) {
    LARGE_INTEGER ticks, hz;
    if (id != CLOCK_MONOTONIC || !QueryPerformanceFrequency(&hz) || !QueryPerformanceCounter(&ticks))
        return -1;
    v->tv_sec = ticks.QuadPart / hz.QuadPart;
    v->tv_nsec = (long)((ticks.QuadPart % hz.QuadPart) * 1000000000LL / hz.QuadPart);
    return 0;
}
