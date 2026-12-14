#ifndef CT2VK_FILE_H
#define CT2VK_FILE_H

#include "ct2vk.h"
#include "ct2vk_format.h"
#include "../pal/pal.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char* data;
    uint16_t    len;
    uint8_t     flags;
} ct2vk_vocab_piece_t;

typedef struct {
    const ct2vk_tensor_entry_t* entry;
    const void*                 data;
    const void*                 scales;
} ct2vk_tensor_view_t;

typedef struct {
    pal_file_map_t              map;
    ct2vk_header_t              hdr;

    const ct2vk_tensor_entry_t* tensors;
    uint32_t                    tensor_count;
    int32_t*                    hash_slots;
    uint32_t                    hash_mask;

    ct2vk_vocab_piece_t*        vocab;
    uint32_t                    vocab_count;

    const ct2vk_prompt_entry_t* prompts;
    uint32_t                    prompt_count;
} ct2vk_file_t;

ct2vk_status_t ct2vk_file_open(const char* path, int verify_sha256, ct2vk_file_t* out_file);
void           ct2vk_file_close(ct2vk_file_t* file);

int            ct2vk_file_find_tensor(const ct2vk_file_t* file,
                                      const char* name,
                                      ct2vk_tensor_view_t* out_view);

const ct2vk_prompt_entry_t* ct2vk_file_find_prompt(const ct2vk_file_t* file, const char* lang);

#endif /* CT2VK_FILE_H */
