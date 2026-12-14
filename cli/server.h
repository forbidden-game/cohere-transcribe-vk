#ifndef CT2VK_CLI_SERVER_H
#define CT2VK_CLI_SERVER_H

#include "ct2vk.h"

#include <stdint.h>

typedef struct {
    const char* model_path;
    const char* host;            /* NULL or "" -> "127.0.0.1" */
    uint16_t    port;            /* 0 -> disable TCP HTTP listener */
    const char* uds_path;        /* NULL or "" -> disable UDS listener */
    int32_t     device_index;    /* -1 -> auto */
    uint32_t    idle_unload_sec; /* 0 -> keep model permanently resident */
    int         verify_sha256;
} ct2vk_server_opts_t;

int ct2vk_run_server(const ct2vk_server_opts_t* opts);

#endif /* CT2VK_CLI_SERVER_H */
