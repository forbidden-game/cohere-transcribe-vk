#include "spm.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static int parse_byte_token(const char* s, uint16_t len, uint8_t* out_byte) {
    if (len != 6u) return 0;
    if (s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return 0;
    int hi = hex_val(s[3]);
    int lo = hex_val(s[4]);
    if (hi < 0 || lo < 0) return 0;
    *out_byte = (uint8_t)((hi << 4) | lo);
    return 1;
}

static int is_ascii_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

/* Decode one UTF-8 codepoint; advances *p by >= 1 byte. */
static uint32_t utf8_next(const unsigned char** p, const unsigned char* end) {
    const unsigned char* s = *p;
    unsigned char b0 = s[0];
    if (b0 < 0x80u) {
        *p = s + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && (s + 2) <= end) {
        uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        *p = s + 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && (s + 3) <= end) {
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12)
                    | ((uint32_t)(s[1] & 0x3Fu) << 6)
                    | (uint32_t)(s[2] & 0x3Fu);
        *p = s + 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && (s + 4) <= end) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18)
                    | ((uint32_t)(s[1] & 0x3Fu) << 12)
                    | ((uint32_t)(s[2] & 0x3Fu) << 6)
                    | (uint32_t)(s[3] & 0x3Fu);
        *p = s + 4;
        return cp;
    }
    *p = s + 1;
    return 0xFFFDu;
}

static int is_cjk_or_kana(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu)
        || (cp >= 0x3400u && cp <= 0x4DBFu)
        || (cp >= 0x20000u && cp <= 0x2A6DFu)
        || (cp >= 0x2A700u && cp <= 0x2B73Fu)
        || (cp >= 0x2B740u && cp <= 0x2B81Fu)
        || (cp >= 0x2B820u && cp <= 0x2CEAFu)
        || (cp >= 0xF900u && cp <= 0xFAFFu)
        || (cp >= 0x2F800u && cp <= 0x2FA1Fu)
        || (cp >= 0x3040u && cp <= 0x30FFu)
        || (cp >= 0x31F0u && cp <= 0x31FFu)
        || (cp >= 0xFF66u && cp <= 0xFF9Fu);
}

static int is_letter_approx(uint32_t cp) {
    if (is_cjk_or_kana(cp)) return 1;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) return 1; /* Latin ext */
    if (cp >= 0x0370u && cp <= 0x052Fu) return 1; /* Greek + Cyrillic */
    if (cp >= 0x0600u && cp <= 0x06FFu) return 1; /* Arabic */
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return 1; /* Hangul */
    if (cp >= 0x1E00u && cp <= 0x1EFFu) return 1; /* Vietnamese Latin ext */
    return 0;
}

static int is_mostly_cjk_or_kana(const char* text) {
    const unsigned char* p = (const unsigned char*)text;
    const unsigned char* end = p + strlen(text);
    size_t letters = 0, cjk = 0;
    while (p < end) {
        uint32_t cp = utf8_next(&p, end);
        if (is_letter_approx(cp)) {
            letters++;
            if (is_cjk_or_kana(cp)) cjk++;
        }
    }
    return (2u * cjk) > letters;
}

ct2vk_status_t ct2vk_prompt_build(const ct2vk_file_t* file,
                                  const char* language,
                                  ct2vk_style_t style,
                                  uint32_t out_ids[8],
                                  uint32_t* out_len,
                                  int* out_no_space_join) {
    if (!file || !out_ids || !out_len) return CT2VK_ERR_INVALID_ARG;
    const ct2vk_prompt_entry_t* pe = ct2vk_file_find_prompt(file, language);
    if (!pe) return CT2VK_ERR_UNSUPPORTED_LANG;

    if (style == CT2VK_STYLE_CLEAN) {
        *out_len = pe->clean_len;
        memcpy(out_ids, pe->clean_ids, sizeof(pe->clean_ids));
    } else if (style == CT2VK_STYLE_VERBATIM) {
        *out_len = pe->verbatim_len;
        memcpy(out_ids, pe->verbatim_ids, sizeof(pe->verbatim_ids));
    } else {
        return CT2VK_ERR_INVALID_ARG;
    }

    if (out_no_space_join) {
        *out_no_space_join = (pe->flags & CT2VK_PROMPT_FLAG_NO_SPACE_JOIN) ? 1 : 0;
    }
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_spm_decode(const ct2vk_file_t* file,
                                const uint32_t* token_ids,
                                size_t n_tokens,
                                char** out_utf8) {
    if (!file || !out_utf8 || (!token_ids && n_tokens > 0)) return CT2VK_ERR_INVALID_ARG;

    /* Upper bound on decoded bytes: sum of piece lengths + 1 */
    size_t cap = 16u;
    for (size_t i = 0; i < n_tokens; ++i) {
        uint32_t tid = token_ids[i];
        if (tid < file->vocab_count && !(file->vocab[tid].flags & CT2VK_VOCAB_FLAG_SPECIAL)) {
            cap += file->vocab[tid].len;
        }
    }

    char* buf = (char*)malloc(cap + 1u);
    if (!buf) return CT2VK_ERR_OOM;

    size_t len = 0;
    for (size_t i = 0; i < n_tokens; ++i) {
        uint32_t tid = token_ids[i];
        if (tid >= file->vocab_count) continue;
        const ct2vk_vocab_piece_t* vp = &file->vocab[tid];
        if (vp->flags & CT2VK_VOCAB_FLAG_SPECIAL) continue;

        uint8_t byte_val = 0;
        if (parse_byte_token(vp->data, vp->len, &byte_val)) {
            buf[len++] = (char)byte_val;
            continue;
        }

        /* Replace SentencePiece U+2581 (0xE2 0x96 0x81) with ASCII space ' ' */
        const unsigned char* s = (const unsigned char*)vp->data;
        size_t j = 0;
        while (j < vp->len) {
            if (j + 2u < vp->len && s[j] == 0xE2u && s[j + 1u] == 0x96u && s[j + 2u] == 0x81u) {
                buf[len++] = ' ';
                j += 3u;
            } else {
                buf[len++] = (char)s[j++];
            }
        }
    }
    buf[len] = '\0';

    /* Strip leading/trailing whitespace matching HuggingFace Strip + CohereAsrV2Processor.decode */
    size_t start = 0;
    while (start < len && is_ascii_ws((unsigned char)buf[start])) start++;
    size_t end = len;
    while (end > start && is_ascii_ws((unsigned char)buf[end - 1u])) end--;

    size_t final_len = end - start;
    if (start > 0 && final_len > 0) memmove(buf, buf + start, final_len);
    buf[final_len] = '\0';

    *out_utf8 = buf;
    return CT2VK_OK;
}

ct2vk_status_t ct2vk_spm_join_chunks(const char* const* chunks,
                                     size_t n_chunks,
                                     const char* language,
                                     int no_space_hint,
                                     char** out_utf8) {
    if (!out_utf8 || (!chunks && n_chunks > 0)) return CT2VK_ERR_INVALID_ARG;

    /* Collect non-empty trimmed chunk slices */
    size_t total_len = 0;
    size_t non_empty = 0;
    for (size_t i = 0; i < n_chunks; ++i) {
        const char* s = chunks[i];
        if (!s) continue;
        size_t l = strlen(s);
        size_t a = 0, b = l;
        while (a < b && is_ascii_ws((unsigned char)s[a])) a++;
        while (b > a && is_ascii_ws((unsigned char)s[b - 1u])) b--;
        if (b > a) {
            total_len += (b - a);
            non_empty++;
        }
    }

    if (non_empty == 0) {
        char* empty = (char*)calloc(1, 1);
        if (!empty) return CT2VK_ERR_OOM;
        *out_utf8 = empty;
        return CT2VK_OK;
    }

    int is_auto = (!language || language[0] == '\0' || strcmp(language, "auto") == 0);
    int use_no_space = no_space_hint;

    /* First build unspaced string if auto-language to run script check matching upstream */
    char* out = (char*)malloc(total_len + non_empty + 1u);
    if (!out) return CT2VK_ERR_OOM;

    if (is_auto && !use_no_space) {
        size_t pos = 0;
        for (size_t i = 0; i < n_chunks; ++i) {
            const char* s = chunks[i];
            if (!s) continue;
            size_t l = strlen(s);
            size_t a = 0, b = l;
            while (a < b && is_ascii_ws((unsigned char)s[a])) a++;
            while (b > a && is_ascii_ws((unsigned char)s[b - 1u])) b--;
            if (b > a) {
                memcpy(out + pos, s + a, b - a);
                pos += (b - a);
            }
        }
        out[pos] = '\0';
        if (is_mostly_cjk_or_kana(out)) {
            *out_utf8 = out;
            return CT2VK_OK;
        }
    }

    const char sep = use_no_space ? '\0' : ' ';
    size_t pos = 0;
    size_t emitted = 0;
    for (size_t i = 0; i < n_chunks; ++i) {
        const char* s = chunks[i];
        if (!s) continue;
        size_t l = strlen(s);
        size_t a = 0, b = l;
        while (a < b && is_ascii_ws((unsigned char)s[a])) a++;
        while (b > a && is_ascii_ws((unsigned char)s[b - 1u])) b--;
        if (b > a) {
            if (emitted > 0 && sep != '\0') out[pos++] = sep;
            memcpy(out + pos, s + a, b - a);
            pos += (b - a);
            emitted++;
        }
    }
    out[pos] = '\0';
    *out_utf8 = out;
    return CT2VK_OK;
}
