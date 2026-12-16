#include "pal.h"

/*
 * Reserved Win32 Platform Abstraction Layer slot (Milestone M5).
 * Keep all Win32 headers (<windows.h>, <winsock2.h>, <afunix.h>, CreateFileMapping,
 * SRWLOCK, QueryPerformanceCounter, WSAPoll) isolated exclusively inside this file.
 */

struct pal_mutex {
    int reserved;
};

struct pal_thread {
    int reserved;
};

int pal_mmap_readonly(const char* path, pal_file_map_t* out_map) {
    (void)path; (void)out_map;
    return -1; /* TODO(M5): CreateFileW + CreateFileMappingW + MapViewOfFile */
}

void pal_munmap(pal_file_map_t* map) {
    (void)map; /* TODO(M5): UnmapViewOfFile + CloseHandle */
}

double pal_time_now_ms(void) {
    return 0.0; /* TODO(M5): QueryPerformanceCounter / QueryPerformanceFrequency */
}

pal_mutex_t* pal_mutex_create(void) { return NULL; }
void pal_mutex_destroy(pal_mutex_t* mtx) { (void)mtx; }
void pal_mutex_lock(pal_mutex_t* mtx) { (void)mtx; }
void pal_mutex_unlock(pal_mutex_t* mtx) { (void)mtx; }

uint32_t pal_cpu_count(void) {
    return 1u; /* TODO(M5): GetSystemInfo */
}

pal_thread_t* pal_thread_create(pal_thread_fn fn, void* arg) {
    (void)fn; (void)arg;
    return NULL; /* TODO(M5): CreateThread / _beginthreadex */
}

void pal_thread_join(pal_thread_t* th) {
    (void)th; /* TODO(M5): WaitForSingleObject + CloseHandle */
}

int pal_net_init(void) { return -1; /* TODO(M5): WSAStartup */ }
void pal_net_cleanup(void) { /* TODO(M5): WSACleanup */ }

pal_socket_t pal_tcp_listen(const char* host, uint16_t port) {
    (void)host; (void)port;
    return PAL_INVALID_SOCKET;
}

pal_socket_t pal_uds_listen(const char* path) {
    (void)path;
    return PAL_INVALID_SOCKET; /* TODO(M5): Windows 10 1803+ AF_UNIX */
}

void pal_uds_unlink(const char* path) { (void)path; }

int pal_poll_two(pal_socket_t s0, pal_socket_t s1, int timeout_ms) {
    (void)s0; (void)s1; (void)timeout_ms;
    return -1; /* TODO(M5): WSAPoll */
}

pal_socket_t pal_socket_accept(pal_socket_t listen_sock) {
    (void)listen_sock;
    return PAL_INVALID_SOCKET;
}

int pal_socket_set_timeout(pal_socket_t sock, int timeout_ms) {
    (void)sock; (void)timeout_ms;
    return -1;
}

ptrdiff_t pal_socket_recv(pal_socket_t sock, void* buf, size_t len) {
    (void)sock; (void)buf; (void)len;
    return -1;
}

int pal_socket_recv_all(pal_socket_t sock, void* buf, size_t len) {
    (void)sock; (void)buf; (void)len;
    return -1;
}

int pal_socket_send_all(pal_socket_t sock, const void* buf, size_t len) {
    (void)sock; (void)buf; (void)len;
    return -1;
}

void pal_socket_close(pal_socket_t sock) { (void)sock; }

void pal_install_stop_handler(volatile sig_atomic_t* stop_flag) {
    (void)stop_flag; /* TODO(M5): SetConsoleCtrlHandler */
}
