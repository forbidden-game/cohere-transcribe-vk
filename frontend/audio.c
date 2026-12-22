#define _GNU_SOURCE
/* Audio encoding and Base64 helpers shared across HTTP ASR providers. */
#include "audio.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define MAX_PCM_BYTES (32000L * 181L)
#define MAX_OPUS_BYTES (8 * 1024 * 1024)

int asr_encode_ogg_opus(int pcm_fd, unsigned char **out_buf, size_t *out_len,
                        char *error, size_t error_cap) {
    *out_buf = NULL;
    *out_len = 0;

    struct stat st;
    if (fstat(pcm_fd, &st) || st.st_size < 0 || st.st_size > MAX_PCM_BYTES || st.st_size % 2) {
        snprintf(error, error_cap, "Invalid or oversized PCM16 recording");
        return -1;
    }

    char path[] = "/tmp/ct2vk-dictate-XXXXXX.ogg";
    int temp = mkstemps(path, 4);
    if (temp < 0) {
        snprintf(error, error_cap, "Cannot create compressed audio buffer");
        return -1;
    }
    close(temp);

    pid_t pid = fork();
    if (pid == 0) {
        if (dup2(pcm_fd, STDIN_FILENO) < 0 || lseek(STDIN_FILENO, 0, SEEK_SET) < 0) {
            _exit(126);
        }
        int quiet = open("/dev/null", O_WRONLY);
        if (quiet >= 0) {
            dup2(quiet, STDOUT_FILENO);
            dup2(quiet, STDERR_FILENO);
            close(quiet);
        }
        execlp("ffmpeg", "ffmpeg", "-nostdin", "-v", "error", "-y",
               "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
               "-c:a", "libopus", "-b:a", "24k", "-vbr", "on", "-application", "voip",
               "-compression_level", "5", "-f", "ogg", path, (char *)NULL);
        _exit(127);
    }

    int status = 0;
    if (pid > 0) {
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    }
    if (pid < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) {
        unlink(path);
        snprintf(error, error_cap, "Opus compression failed; original recording is preserved");
        return -1;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    unlink(path);
    struct stat ogg_st;
    if (fd < 0 || fstat(fd, &ogg_st) || ogg_st.st_size <= 0 || ogg_st.st_size > MAX_OPUS_BYTES) {
        if (fd >= 0) close(fd);
        snprintf(error, error_cap, "Invalid compressed recording");
        return -1;
    }

    size_t size = (size_t)ogg_st.st_size;
    unsigned char *data = malloc(size);
    if (!data) {
        close(fd);
        snprintf(error, error_cap, "Cannot allocate compressed audio");
        return -1;
    }

    size_t pos = 0;
    while (pos < size) {
        ssize_t n = read(fd, data + pos, size - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            free(data);
            close(fd);
            snprintf(error, error_cap, "Cannot read compressed audio");
            return -1;
        }
        pos += (size_t)n;
    }
    close(fd);
    *out_buf = data;
    *out_len = size;
    return 0;
}

char *asr_base64_encode(const unsigned char *data, size_t len) {
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char *out = malloc(4 * ((len + 2) / 3) + 1);
    if (!out) return NULL;
    size_t pos = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)data[i] << 16;
        if (i + 1 < len) v |= (uint32_t)data[i + 1] << 8;
        if (i + 2 < len) v |= data[i + 2];
        out[pos++] = alphabet[(v >> 18) & 63];
        out[pos++] = alphabet[(v >> 12) & 63];
        out[pos++] = (i + 1 < len) ? alphabet[(v >> 6) & 63] : '=';
        out[pos++] = (i + 2 < len) ? alphabet[v & 63] : '=';
    }
    out[pos] = 0;
    return out;
}

int asr_audio_self_test(void) {
    const unsigned char values[] = {0, 1, 2, 253, 254, 255};
    char *s = asr_base64_encode(values, sizeof(values));
    int failed = !s || strcmp(s, "AAEC/f7/");
    free(s);
    s = asr_base64_encode((const unsigned char *)"M", 1);
    failed |= !s || strcmp(s, "TQ==");
    free(s);
    s = asr_base64_encode((const unsigned char *)"Ma", 2);
    failed |= !s || strcmp(s, "TWE=");
    free(s);
    if (!failed) puts("Audio/Base64 self-tests passed: padding and binary encoding");
    return failed;
}
