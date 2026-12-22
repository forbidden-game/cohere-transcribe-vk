#ifndef EIPI10_ASR_POSTPROCESS_H
#define EIPI10_ASR_POSTPROCESS_H

#include <json-c/json.h>
#include <limits.h>
#include <stdatomic.h>
#include <stddef.h>

#define ASR_PP_MAX_TURNS 32

struct asr_postprocess_config {
    int    enabled;
    char   url[512];
    char   model[128];
    char   credential_json[PATH_MAX];
    char   credential_field[64];
    char   session_id[128];
    char   prompt_file[PATH_MAX];
    int    disable_thinking;
    size_t min_chars;
    long   timeout_ms;
};

struct asr_pp_turn {
    char *user_msg;
    char *assistant_msg;
};

/* Stateful multi-turn LLM revision session for incremental in-speech dictation.
   Preserves a byte-identical system prompt + prior turns prefix so provider
   automatic KV prefix caching hits across every incremental turn. */
struct asr_pp_session {
    struct asr_postprocess_config cfg;
    char *sys_prompt;
    char *token;
    struct asr_pp_turn turns[ASR_PP_MAX_TURNS];
    size_t turn_count;
};

/* Parses optional "postprocess" object inside provider.json.
   Returns 1 if omitted/disabled or valid enabled config; -1 on invalid config. */
int asr_postprocess_parse_config(struct json_object *root, struct asr_postprocess_config *cfg);

/* Context-aware full-width Chinese punctuation fallback (<0.1 ms, zero network). */
size_t asr_postprocess_cjk_punct(const char *src, char *dst, size_t cap);

/* Appends a text segment onto dst with CJK/ASCII boundary spacing. */
size_t asr_stitch_text(char *dst, size_t dst_cap, const char *piece);

/* Appends a raw ASR segment onto dst for whole-utterance LLM consolidation.
   - If prev_forced_cut != 0: inserts a single space separator so forced mid-speech
     cuts never fuse adjacent CJK characters.
   - If strip_forced_end != 0: strips an artificial chunk-EOF period (。 / .) emitted
     by local ASR at a forced energy-valley cut when more speech follows. */
size_t asr_stitch_raw_segment(char *dst, size_t dst_cap, const char *piece,
                              int prev_forced_cut, int strip_forced_end);

/* Applies optional single-shot LLM post-processing in-place on a normalized
   asr_transcribe() result object {"type":"final","text":...,"metrics":...}.
   Never fails dictation: on bypass, timeout, offline, or circuit-breaker trip,
   falls back gracefully to local CJK-punctuated text and records status in metrics. */
void asr_postprocess_result(const struct asr_postprocess_config *cfg, struct json_object *result);

/* Initializes/destroys a multi-turn revision session (loads prompt & credential once). */
void asr_pp_session_init(struct asr_pp_session *sess, const struct asr_postprocess_config *cfg);
void asr_pp_session_destroy(struct asr_pp_session *sess);

/* Runs one revision turn against the current multi-turn conversation history.
   - If is_speculative == 0: commits (raw_text, result) into history on completion.
   - If is_speculative != 0: evaluates against current history without mutating it,
     and aborts promptly if cancel != NULL && atomic_load(cancel) != 0 (status="cancelled").
   Returns 1 if LLM output was accepted, 0 if fallback/bypass/cancelled was used. */
int asr_pp_session_revise_turn(struct asr_pp_session *sess, const char *raw_text,
                               int is_speculative, const atomic_int *cancel,
                               char *out, size_t out_cap,
                               const char **status_out, double *elapsed_out);

/* Promotes a cached speculative (raw_text, revised_text) pair into session history. */
void asr_pp_session_commit_turn(struct asr_pp_session *sess, const char *raw_text,
                                const char *revised_text);

int asr_postprocess_self_test(void);

#endif
