#define _POSIX_C_SOURCE 200809L

#include "pal.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

struct pal_mutex {
    pthread_mutex_t handle;
};

struct pal_thread {
    pthread_t     handle;
    pal_thread_fn fn;
    void*         arg;
};

static void* posix_thread_trampoline(void* p) {
    struct pal_thread* th = (struct pal_thread*)p;
    th->fn(th->arg);
    return NULL;
}

static volatile sig_atomic_t* g_stop_flag = NULL;

static void posix_stop_handler(int sig) {
    (void)sig;
    if (g_stop_flag) *g_stop_flag = 1;
}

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

uint32_t pal_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) return 1u;
    if (n > 64) return 64u;
    return (uint32_t)n;
}

pal_thread_t* pal_thread_create(pal_thread_fn fn, void* arg) {
    if (!fn) return NULL;
    pal_thread_t* th = (pal_thread_t*)malloc(sizeof(*th));
    if (!th) return NULL;
    th->fn = fn;
    th->arg = arg;
    if (pthread_create(&th->handle, NULL, posix_thread_trampoline, th) != 0) {
        free(th);
        return NULL;
    }
    return th;
}

void pal_thread_join(pal_thread_t* th) {
    if (!th) return;
    pthread_join(th->handle, NULL);
    free(th);
}

int pal_net_init(void) {
    signal(SIGPIPE, SIG_IGN);
    return 0;
}

void pal_net_cleanup(void) {
}

pal_socket_t pal_tcp_listen(const char* host, uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return PAL_INVALID_SOCKET;

    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (!host || host[0] == '\0' || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(fd);
        return PAL_INVALID_SOCKET;
    }

    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(fd, 16) != 0) {
        close(fd);
        return PAL_INVALID_SOCKET;
    }
    return (pal_socket_t)fd;
}

pal_socket_t pal_uds_listen(const char* path) {
    if (!path || path[0] == '\0') return PAL_INVALID_SOCKET;
    struct sockaddr_un addr;
    if (strlen(path) >= sizeof(addr.sun_path)) return PAL_INVALID_SOCKET;

    unlink(path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return PAL_INVALID_SOCKET;

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, strlen(path) + 1u);

    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(fd, 16) != 0) {
        close(fd);
        return PAL_INVALID_SOCKET;
    }
    chmod(path, 0600);
    return (pal_socket_t)fd;
}

void pal_uds_unlink(const char* path) {
    if (path && path[0] != '\0') unlink(path);
}

int pal_poll_two(pal_socket_t s0, pal_socket_t s1, int timeout_ms) {
    struct pollfd fds[2];
    nfds_t nfds = 0;
    int map[2] = {0, 0};

    if (s0 != PAL_INVALID_SOCKET) {
        fds[nfds].fd = (int)s0;
        fds[nfds].events = POLLIN;
        fds[nfds].revents = 0;
        map[nfds] = 1;
        nfds++;
    }
    if (s1 != PAL_INVALID_SOCKET) {
        fds[nfds].fd = (int)s1;
        fds[nfds].events = POLLIN;
        fds[nfds].revents = 0;
        map[nfds] = 2;
        nfds++;
    }
    if (nfds == 0) return -1;

    int rc = poll(fds, nfds, timeout_ms);
    if (rc < 0) return (errno == EINTR) ? 0 : -1;
    if (rc == 0) return 0;

    int mask = 0;
    for (nfds_t i = 0; i < nfds; ++i) {
        if (fds[i].revents & (POLLIN | POLLHUP | POLLERR)) mask |= map[i];
    }
    return mask;
}

pal_socket_t pal_socket_accept(pal_socket_t listen_sock) {
    if (listen_sock == PAL_INVALID_SOCKET) return PAL_INVALID_SOCKET;
    int cfd = accept((int)listen_sock, NULL, NULL);
    return (cfd >= 0) ? (pal_socket_t)cfd : PAL_INVALID_SOCKET;
}

int pal_socket_set_timeout(pal_socket_t sock, int timeout_ms) {
    if (sock == PAL_INVALID_SOCKET) return -1;
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    if (setsockopt((int)sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return -1;
    if (setsockopt((int)sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return -1;
    return 0;
}

ptrdiff_t pal_socket_recv(pal_socket_t sock, void* buf, size_t len) {
    if (sock == PAL_INVALID_SOCKET || (!buf && len > 0u)) return -1;
    for (;;) {
        ssize_t n = recv((int)sock, buf, len, 0);
        if (n < 0 && errno == EINTR) continue;
        return (ptrdiff_t)n;
    }
}

int pal_socket_recv_all(pal_socket_t sock, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0u;
    while (got < len) {
        ptrdiff_t n = pal_socket_recv(sock, p + got, len - got);
        if (n <= 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

int pal_socket_send_all(pal_socket_t sock, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send((int)sock, p + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

void pal_socket_close(pal_socket_t sock) {
    if (sock != PAL_INVALID_SOCKET) close((int)sock);
}

void pal_install_stop_handler(volatile sig_atomic_t* stop_flag) {
    g_stop_flag = stop_flag;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = posix_stop_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}
