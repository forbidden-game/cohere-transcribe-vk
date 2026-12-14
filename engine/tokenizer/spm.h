#ifndef CT2VK_SPM_H
#define CT2VK_SPM_H

#include "ct2vk.h"
#include "../format/ct2vk_file.h"

#include <stddef.h>
#include <stdint.h>

/* Resolve official decoder prompt token IDs from .ct2vk metadata table. */
ct2vk_status_t ct2vk_prompt_build(const ct2vk_file_t* file,
                                  const char* language,
                                  ct2vk_style_t style,
                                  uint32_t out_ids[8],
                                  uint32_t* out_len,
                                  int* out_no_space_join);

/* Decode token IDs to newly allocated UTF-8 string (free() by caller). */
ct2vk_status_t ct2vk_spm_decode(const ct2vk_file_t* file,
                                const uint32_t* token_ids,
                                size_t n_tokens,
                                char** out_utf8);

/* Join decoded multi-chunk transcripts matching CohereAsrV2Processor.decode(). */
ct2vk_status_t ct2vk_spm_join_chunks(const char* const* chunks,
                                     size_t n_chunks,
                                     const char* language,
                                     int no_space_hint,
                                     char** out_utf8);

#endif /* CT2VK_SPM_H */
