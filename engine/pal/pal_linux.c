#define _POSIX_C_SOURCE 200809L

#include "pal.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct pal_mutex {
    pthread_mutex_t handle;
};

int pal_mmap_readonly(const char* path, pal_file_map_t* out_map) {
    if (!path || !out_map) return -1;
    memset(out_map, 0, sizeof(*out_map));

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }

    size_t sz = (size_t)st.st_size;
    void* ptr = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return -1;

    out_map->data = (const uint8_t*)ptr;
    out_map->size = sz;
    return 0;
}

void pal_munmap(pal_file_map_t* map) {
    if (!map) return;
    if (map->data && map->size > 0) {
        munmap((void*)(uintptr_t)map->data, map->size);
    }
    memset(map, 0, sizeof(*map));
}

double pal_time_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

pal_mutex_t* pal_mutex_create(void) {
    pal_mutex_t* mtx = (pal_mutex_t*)malloc(sizeof(*mtx));
    if (!mtx) return NULL;
    if (pthread_mutex_init(&mtx->handle, NULL) != 0) {
        free(mtx);
        return NULL;
    }
    return mtx;
}

void pal_mutex_destroy(pal_mutex_t* mtx) {
    if (!mtx) return;
    pthread_mutex_destroy(&mtx->handle);
    free(mtx);
}

void pal_mutex_lock(pal_mutex_t* mtx) {
    if (mtx) pthread_mutex_lock(&mtx->handle);
}

void pal_mutex_unlock(pal_mutex_t* mtx) {
    if (mtx) pthread_mutex_unlock(&mtx->handle);
}
