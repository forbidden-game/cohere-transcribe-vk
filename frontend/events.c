#define _GNU_SOURCE
/* Status stream for the HUD: subscriber registry, state replay and level meter. */
#include "events.h"
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

/* The HUD plus one bar widget per monitor; a restarted shell frees its slots
   as soon as the next line fails to send. */
#define SUBSCRIBERS 8
#define LINE_MAX_BYTES 256
/* 640 samples at 16 kHz: 25 level updates per second, enough for a fluid meter. */
#define LEVEL_SAMPLES 640
/* Loudness window mapped onto 0..1. Room noise sits near the floor and normal
   speech lands around 0.6-0.8, so the meter moves visibly without clipping. */
#define LEVEL_FLOOR_DB -60.0
#define LEVEL_RANGE_DB 48.0

static const char idle_line[] = "{\"state\":\"idle\"}\n";
/* The worker thread publishes while the control thread adds subscribers. */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int subscribers[SUBSCRIBERS] = {-1, -1, -1, -1, -1, -1, -1, -1};
_Static_assert(SUBSCRIBERS == 8, "initialize every subscriber slot to -1");
static char sticky_line[LINE_MAX_BYTES];

/* Meter state belongs to the single recording worker; no locking needed. */
static struct {
    double squares;
    int samples, low_byte, has_low_byte;
} meter;

static int deliver(int fd, const char *line) {
    size_t len = strlen(line);
    return send(fd, line, len, MSG_NOSIGNAL | MSG_DONTWAIT) == (ssize_t)len ? 0 : -1;
}

static void broadcast(const char *line) {
    for (int i = 0; i < SUBSCRIBERS; i++) {
        if (subscribers[i] >= 0 && deliver(subscribers[i], line)) {
            close(subscribers[i]);
            subscribers[i] = -1;
        }
    }
}

void ev_subscribe(int fd) {
    pthread_mutex_lock(&lock);
    int slot = 0;
    for (int i = 0; i < SUBSCRIBERS; i++) {
        if (subscribers[i] < 0) { slot = i; break; }
    }
    /* All slots taken: a restarted shell left stale connections behind. */
    if (subscribers[slot] >= 0) close(subscribers[slot]);
    subscribers[slot] = fd;
    if (deliver(fd, sticky_line[0] ? sticky_line : idle_line)) {
        close(fd);
        subscribers[slot] = -1;
    }
    pthread_mutex_unlock(&lock);
}

int ev_subscribers(void) {
    int count = 0;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < SUBSCRIBERS; i++) count += subscribers[i] >= 0;
    pthread_mutex_unlock(&lock);
    return count;
}

void ev_state(int sticky, const char *format, ...) {
    char line[LINE_MAX_BYTES];
    va_list args;
    va_start(args, format);
    int n = vsnprintf(line, sizeof(line) - 1, format, args);
    va_end(args);
    if (n < 0 || (size_t)n >= sizeof(line) - 1) return;
    line[n] = '\n';
    line[n + 1] = 0;
    pthread_mutex_lock(&lock);
    if (sticky) memcpy(sticky_line, line, (size_t)n + 2);
    else sticky_line[0] = 0;
    broadcast(line);
    pthread_mutex_unlock(&lock);
}

static double level_of(double mean_square) {
    if (mean_square <= 0) return 0;
    double db = 10 * log10(mean_square / (32768.0 * 32768.0));
    double level = (db - LEVEL_FLOOR_DB) / LEVEL_RANGE_DB;
    return level < 0 ? 0 : level > 1 ? 1 : level;
}

void ev_audio_begin(void) {
    memset(&meter, 0, sizeof(meter));
}

void ev_audio(const unsigned char *pcm, size_t len) {
    for (size_t i = 0; i < len; i++) {
        /* A pipe read may end between the two bytes of a sample. */
        if (!meter.has_low_byte) {
            meter.low_byte = pcm[i];
            meter.has_low_byte = 1;
            continue;
        }
        int16_t sample = (int16_t)(meter.low_byte | pcm[i] << 8);
        meter.has_low_byte = 0;
        meter.squares += (double)sample * sample;
        if (++meter.samples < LEVEL_SAMPLES) continue;
        char line[48];
        snprintf(line, sizeof(line), "{\"level\":%.3f}\n", level_of(meter.squares / LEVEL_SAMPLES));
        meter.squares = 0;
        meter.samples = 0;
        pthread_mutex_lock(&lock);
        broadcast(line);
        pthread_mutex_unlock(&lock);
    }
}

int ev_self_test(void) {
    if (level_of(0) != 0 || level_of(32767.0 * 32767.0) < 0.999) return 1;
    /* -30 dBFS, ordinary speech: (60 - 30) / 48. */
    if (fabs(level_of(32768.0 * 32768.0 / 1000) - 0.625) > 1e-6) return 1;

    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair)) return 1;
    ev_subscribe(pair[0]);
    ev_state(1, "{\"state\":\"recording\"}");
    /* Two meter windows of full-scale samples, fed in odd-sized pieces. */
    unsigned char pcm[LEVEL_SAMPLES * 4];
    for (size_t i = 0; i < sizeof(pcm); i += 2) { pcm[i] = 0xff; pcm[i + 1] = 0x7f; }
    ev_audio_begin();
    for (size_t at = 0; at < sizeof(pcm); at += 333) {
        ev_audio(pcm + at, sizeof(pcm) - at < 333 ? sizeof(pcm) - at : 333);
    }
    ev_state(0, "{\"state\":\"done\"}");
    char got[512];
    ssize_t n = recv(pair[1], got, sizeof(got) - 1, MSG_DONTWAIT);
    const char *expected = "{\"state\":\"idle\"}\n{\"state\":\"recording\"}\n"
                           "{\"level\":1.000}\n{\"level\":1.000}\n{\"state\":\"done\"}\n";
    int failed = n < 0 || (got[n] = 0, strcmp(got, expected));

    /* A terminal state is not replayed; a hung-up subscriber is dropped. */
    int late[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, late)) return 1;
    ev_subscribe(late[0]);
    n = recv(late[1], got, sizeof(got) - 1, MSG_DONTWAIT);
    failed |= n < 0 || (got[n] = 0, strcmp(got, idle_line));
    close(pair[1]);
    close(late[1]);
    ev_state(0, "{\"state\":\"idle\"}");
    failed |= ev_subscribers() != 0;
    if (!failed) puts("Status stream self-tests passed: level scale, split samples, replay, dead subscribers");
    return failed;
}
