#ifndef CT2VK_PAL_H
#define CT2VK_PAL_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t* data;
    size_t         size;
    void*          os_handle;
    void*          os_mapping;
} pal_file_map_t;

typedef struct pal_mutex pal_mutex_t;

/* Read-only memory-mapped file access (POSIX mmap / Win32 MapViewOfFile). */
int  pal_mmap_readonly(const char* path, pal_file_map_t* out_map);
void pal_munmap(pal_file_map_t* map);

/* Monotonic high-resolution timestamp in milliseconds. */
double pal_time_now_ms(void);

/* Lightweight heap-allocated mutex (keeps OS headers out of pal.h). */
pal_mutex_t* pal_mutex_create(void);
void         pal_mutex_destroy(pal_mutex_t* mtx);
void         pal_mutex_lock(pal_mutex_t* mtx);
void         pal_mutex_unlock(pal_mutex_t* mtx);

#endif /* CT2VK_PAL_H */
