#include "pal.h"

/*
 * Reserved Win32 Platform Abstraction Layer slot (Milestone M5).
 * Keep all Win32 headers (<windows.h>, Winsock2, CreateFileMapping, SRWLOCK,
 * QueryPerformanceCounter) isolated exclusively inside this translation unit.
 */

struct pal_mutex {
    int reserved;
};

int pal_mmap_readonly(const char* path, pal_file_map_t* out_map) {
    (void)path;
    (void)out_map;
    return -1; /* TODO(M5): CreateFileW + CreateFileMappingW + MapViewOfFile */
}

void pal_munmap(pal_file_map_t* map) {
    (void)map; /* TODO(M5): UnmapViewOfFile + CloseHandle */
}

double pal_time_now_ms(void) {
    return 0.0; /* TODO(M5): QueryPerformanceCounter / QueryPerformanceFrequency */
}

pal_mutex_t* pal_mutex_create(void) {
    return NULL; /* TODO(M5): InitializeSRWLock */
}

void pal_mutex_destroy(pal_mutex_t* mtx) {
    (void)mtx;
}

void pal_mutex_lock(pal_mutex_t* mtx) {
    (void)mtx;
}

void pal_mutex_unlock(pal_mutex_t* mtx) {
    (void)mtx;
}
