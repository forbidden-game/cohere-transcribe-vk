#ifndef CT2VK_PAL_H
#define CT2VK_PAL_H

#include <signal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t* data;
    size_t         size;
    void*          os_handle;
    void*          os_mapping;
} pal_file_map_t;

typedef struct pal_mutex  pal_mutex_t;
typedef struct pal_thread pal_thread_t;
typedef void (*pal_thread_fn)(void* arg);

typedef intptr_t pal_socket_t;
#define PAL_INVALID_SOCKET ((pal_socket_t)-1)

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

/* Portable CPU count & lightweight worker threads (POSIX pthread / Win32 CreateThread). */
uint32_t      pal_cpu_count(void);
pal_thread_t* pal_thread_create(pal_thread_fn fn, void* arg);
void          pal_thread_join(pal_thread_t* th);

/* Cross-OS network & local IPC sockets (POSIX sockets / Win32 Winsock2). */
int          pal_net_init(void);
void         pal_net_cleanup(void);
pal_socket_t pal_tcp_listen(const char* host, uint16_t port);
pal_socket_t pal_uds_listen(const char* path);
void         pal_uds_unlink(const char* path);
int          pal_poll_two(pal_socket_t s0, pal_socket_t s1, int timeout_ms);
pal_socket_t pal_socket_accept(pal_socket_t listen_sock);
int          pal_socket_set_timeout(pal_socket_t sock, int timeout_ms);
ptrdiff_t    pal_socket_recv(pal_socket_t sock, void* buf, size_t len);
int          pal_socket_recv_all(pal_socket_t sock, void* buf, size_t len);
int          pal_socket_send_all(pal_socket_t sock, const void* buf, size_t len);
void         pal_socket_close(pal_socket_t sock);

/* Graceful shutdown signal handling (SIGINT / SIGTERM, plus SIGPIPE ignore on POSIX). */
void         pal_install_stop_handler(volatile sig_atomic_t* stop_flag);

#endif /* CT2VK_PAL_H */
