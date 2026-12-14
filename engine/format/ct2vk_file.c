#include "ct2vk_file.h"
#include "sha256.h"

#include <stdlib.h>
#include <string.h>

static uint32_t fnv1a_str(const char* s) {
    uint32_t h = 2166136261u;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 16777619u;
    }
    return h;
}

static int range_valid(uint64_t off, uint64_t len, uint64_t total) {
    return off <= total && len <= (total - off);
}

ct2vk_status_t ct2vk_file_open(const char* path, int verify_sha256, ct2vk_file_t* out_file) {
    if (!path || !out_file) return CT2VK_ERR_INVALID_ARG;
    memset(out_file, 0, sizeof(*out_file));

    if (pal_mmap_readonly(path, &out_file->map) != 0) {
        return CT2VK_ERR_IO;
    }

    const uint8_t* base = out_file->map.data;
    const uint64_t fsz = (uint64_t)out_file->map.size;
    if (fsz < sizeof(ct2vk_header_t)) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_BAD_FORMAT;
    }

    memcpy(&out_file->hdr, base, sizeof(ct2vk_header_t));
    const ct2vk_header_t* h = &out_file->hdr;

    if (memcmp(h->magic, CT2VK_FILE_MAGIC, 8) != 0 ||
        h->format_version != CT2VK_FORMAT_VERSION ||
        h->file_size != fsz ||
        h->tensor_count == 0 || h->tensor_count > 100000u) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_BAD_FORMAT;
    }

    if (!range_valid(h->meta_offset, h->meta_size, fsz) ||
        !range_valid(h->tensor_dir_offset, h->tensor_count * sizeof(ct2vk_tensor_entry_t), fsz) ||
        h->data_offset > fsz ||
        (h->data_offset % CT2VK_DATA_ALIGNMENT) != 0) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_BAD_FORMAT;
    }

    if (verify_sha256) {
        uint8_t digest[32];
        ct2vk_sha256(base + sizeof(ct2vk_header_t), (size_t)(fsz - sizeof(ct2vk_header_t)), digest);
        if (memcmp(digest, h->payload_sha256, 32) != 0) {
            ct2vk_file_close(out_file);
            return CT2VK_ERR_BAD_FORMAT;
        }
    }

    /* Parse metadata blob: [vocab_count, prompt_count] + vocab pieces + prompt entries */
    if (h->meta_size < 8u) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_BAD_FORMAT;
    }

    const uint8_t* mp = base + h->meta_offset;
    const uint8_t* mend = mp + h->meta_size;
    uint32_t vcount = 0, pcount = 0;
    memcpy(&vcount, mp, 4);
    memcpy(&pcount, mp + 4, 4);
    mp += 8;

    if (vcount == 0 || vcount != h->vocab_size || pcount == 0 || pcount > 256u) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_BAD_FORMAT;
    }

    out_file->vocab = (ct2vk_vocab_piece_t*)calloc(vcount, sizeof(ct2vk_vocab_piece_t));
    if (!out_file->vocab) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_OOM;
    }
    out_file->vocab_count = vcount;

    for (uint32_t i = 0; i < vcount; ++i) {
        if ((size_t)(mend - mp) < 4u) {
            ct2vk_file_close(out_file);
            return CT2VK_ERR_BAD_FORMAT;
        }
        uint16_t blen = 0;
        memcpy(&blen, mp, 2);
        uint8_t flags = mp[2];
        mp += 4;
        if ((size_t)(mend - mp) < blen) {
            ct2vk_file_close(out_file);
            return CT2VK_ERR_BAD_FORMAT;
        }
        out_file->vocab[i].data = (const char*)mp;
        out_file->vocab[i].len = blen;
        out_file->vocab[i].flags = flags;
        mp += blen;
    }

    size_t prompt_bytes = (size_t)pcount * sizeof(ct2vk_prompt_entry_t);
    if ((size_t)(mend - mp) != prompt_bytes) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_BAD_FORMAT;
    }
    out_file->prompts = (const ct2vk_prompt_entry_t*)mp;
    out_file->prompt_count = pcount;

    /* Validate tensor directory & build open-addressed FNV-1a lookup table */
    out_file->tensors = (const ct2vk_tensor_entry_t*)(base + h->tensor_dir_offset);
    out_file->tensor_count = (uint32_t)h->tensor_count;

    uint32_t cap = 16u;
    while (cap < out_file->tensor_count * 2u) cap <<= 1u;
    out_file->hash_slots = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    if (!out_file->hash_slots) {
        ct2vk_file_close(out_file);
        return CT2VK_ERR_OOM;
    }
    for (uint32_t i = 0; i < cap; ++i) out_file->hash_slots[i] = -1;
    out_file->hash_mask = cap - 1u;

    for (uint32_t i = 0; i < out_file->tensor_count; ++i) {
        const ct2vk_tensor_entry_t* e = &out_file->tensors[i];
        if (e->name[63] != '\0' || e->ndim < 1u || e->ndim > 4u) {
            ct2vk_file_close(out_file);
            return CT2VK_ERR_BAD_FORMAT;
        }
        if ((e->data_offset % CT2VK_DATA_ALIGNMENT) != 0 ||
            !range_valid(e->data_offset, e->data_bytes, fsz)) {
            ct2vk_file_close(out_file);
            return CT2VK_ERR_BAD_FORMAT;
        }
        if (e->scale_bytes > 0) {
            if ((e->scale_offset % CT2VK_DATA_ALIGNMENT) != 0 ||
                !range_valid(e->scale_offset, e->scale_bytes, fsz)) {
                ct2vk_file_close(out_file);
                return CT2VK_ERR_BAD_FORMAT;
            }
        }
        uint32_t slot = fnv1a_str(e->name) & out_file->hash_mask;
        while (out_file->hash_slots[slot] >= 0) {
            slot = (slot + 1u) & out_file->hash_mask;
        }
        out_file->hash_slots[slot] = (int32_t)i;
    }

    return CT2VK_OK;
}

void ct2vk_file_close(ct2vk_file_t* file) {
    if (!file) return;
    free(file->hash_slots);
    free(file->vocab);
    pal_munmap(&file->map);
    memset(file, 0, sizeof(*file));
}

int ct2vk_file_find_tensor(const ct2vk_file_t* file,
                           const char* name,
                           ct2vk_tensor_view_t* out_view) {
    if (!file || !name || !out_view || !file->hash_slots) return 0;
    uint32_t slot = fnv1a_str(name) & file->hash_mask;
    while (file->hash_slots[slot] >= 0) {
        int32_t idx = file->hash_slots[slot];
        const ct2vk_tensor_entry_t* e = &file->tensors[idx];
        if (strcmp(e->name, name) == 0) {
            out_view->entry = e;
            out_view->data = file->map.data + e->data_offset;
            out_view->scales = (e->scale_bytes > 0) ? (file->map.data + e->scale_offset) : NULL;
            return 1;
        }
        slot = (slot + 1u) & file->hash_mask;
    }
    return 0;
}

const ct2vk_prompt_entry_t* ct2vk_file_find_prompt(const ct2vk_file_t* file, const char* lang) {
    if (!file || !file->prompts) return NULL;
    const char* key = (lang && lang[0] != '\0') ? lang : "auto";
    for (uint32_t i = 0; i < file->prompt_count; ++i) {
        if (strncmp(file->prompts[i].lang, key, 8) == 0) {
            return &file->prompts[i];
        }
    }
    return NULL;
}
