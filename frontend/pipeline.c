#define _GNU_SOURCE
/* In-speech VAD segmentation + background local ASR + speculative single-segment
   preview & whole-utterance global LLM consolidation for fast, seam-free dictation. */
#include "pipeline.h"
#include "asr_provider_internal.h"
#include "postprocess.h"
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PIPE_SAMPLE_RATE          16000u
#define PIPE_BYTES_PER_SEC        (PIPE_SAMPLE_RATE * 2u)
#define PIPE_FRAME_SAMPLES        320u                        /* 20 ms */
#define PIPE_FRAME_BYTES          (PIPE_FRAME_SAMPLES * 2u)   /* 640 B */
#define PIPE_FRAME_MS             20u
#define PIPE_MAX_PCM_BYTES        (PIPE_BYTES_PER_SEC * 185u) /* ~5.92 MB */
#define PIPE_MAX_PIECES           32u
#define PIPE_OUT_TEXT_CAP         (256u * 1024u)

/* VAD & segmentation tuning */
#define VAD_NOISE_INIT            120.0
#define VAD_NOISE_MIN             40.0
#define VAD_NOISE_MAX             900.0
#define VAD_SPEECH_RATIO          2.6
#define VAD_SPEECH_FLOOR          180.0
#define VAD_RESUME_MIN_FRAMES     2u      /* >=40ms speech filters out single-frame key-release clicks */

#define SEG_MIN_COMMIT_MS         8000u   /* normal-pause piece commit >= 8s */
#define SEG_COMMIT_PAUSE_MS       480u    /* >= 480ms silence triggers piece commit */
#define SEG_LONG_PAUSE_MIN_MS     4500u   /* clear sentence pause (>= 900ms) commits >= 4.5s */
#define SEG_LONG_PAUSE_MS         900u
#define SEG_COMMIT_MIN_SPEECH_MS  600u    /* avoid committing pure silence */
#define SEG_MAX_COMMIT_MS         26000u  /* forced energy-valley cut for non-stop speech (<35s ct2vk limit) */
#define SEG_VALLEY_LOOKBACK_MS    6000u   /* search minimum-RMS valley in last 6s */
#define SEG_VALLEY_WINDOW_FRAMES  5u      /* 100 ms valley window */
#define SEG_PAUSE_PAD_MS          180u    /* keep ~180ms padding around silence cut */

#define SPEC_MIN_AUDIO_MS         1800u   /* speculative pause snapshot >= 1.8s */
#define SPEC_MIN_SPEECH_MS        400u    /* >= 400ms speech */
#define SPEC_PAUSE_MS             500u    /* 500ms pause triggers speculative ASR + LLM */
#define SPEC_MAX_PER_SEG          3u      /* cap speculative requests per uncommitted segment */

#define TAIL_MIN_BYTES            (PIPE_BYTES_PER_SEC / 8u) /* 125 ms */

typedef struct json_object *(*pipe_asr_fn)(const struct asr_config *config,
                                           const unsigned char *pcm, size_t pcm_bytes,
                                           const char **failure, char *error, size_t error_cap,
                                           void *user_ctx);

enum piece_state {
    PIECE_QUEUED = 0,
    PIECE_ASR_RUNNING,
    PIECE_ASR_DONE,
    PIECE_ASR_ERR,
};

struct pipe_piece {
    size_t start_byte;
    size_t end_byte;
    int forced_cut;
    enum piece_state state;
    char *raw_text;
    double asr_seconds;
    double engine_encode_ms;
    double engine_decode_ms;
    double engine_total_ms;
    int64_t tokens;
    const char *err_failure;
    char err_msg[256];
};

struct vad_state {
    double noise_rms;
    unsigned char rem[PIPE_FRAME_BYTES];
    size_t rem_len;
    size_t processed_bytes;

    size_t open_start_byte;
    uint32_t open_speech_ms;
    uint32_t silence_ms;
    uint32_t consec_speech_frames;
    size_t last_speech_byte;

    /* Ring of recent frame RMS values for energy-valley lookup */
    double hist_rms[SEG_VALLEY_LOOKBACK_MS / PIPE_FRAME_MS];
    size_t hist_byte[SEG_VALLEY_LOOKBACK_MS / PIPE_FRAME_MS];
    size_t hist_count;
    size_t hist_head;

    /* Speculative pause tracking for current uncommitted segment */
    size_t spec_last_speech_byte;
    uint32_t spec_triggers_in_seg;
};

struct dictation_pipeline {
    struct asr_config config;
    pipe_asr_fn asr_fn;
    void *asr_ctx;

    pthread_mutex_t mu;
    pthread_cond_t asr_cv;
    pthread_cond_t llm_cv;
    pthread_cond_t done_cv;

    pthread_t asr_thread;
    int asr_thread_started;
    pthread_t llm_thread;
    int llm_thread_started;

    /* Append-only raw PCM buffer */
    unsigned char *pcm_buf;
    size_t pcm_len;
    size_t pcm_cap;

    struct vad_state vad;

    /* Committed pieces */
    struct pipe_piece pieces[PIPE_MAX_PIECES];
    size_t piece_count;
    size_t commit_byte;

    /* Speculative snapshot state (non-destructive preview of current uncommitted segment) */
    uint64_t spec_req_gen;
    size_t spec_req_end;

    uint64_t spec_asr_gen;
    size_t spec_asr_start;
    size_t spec_asr_end;
    char *spec_asr_text;
    double spec_asr_seconds;
    double spec_engine_encode_ms;
    double spec_engine_decode_ms;
    double spec_engine_total_ms;
    int64_t spec_tokens;

    uint64_t spec_llm_wanted_gen;
    uint64_t spec_llm_running_gen;
    int spec_llm_running;
    uint64_t spec_llm_done_gen;
    size_t spec_llm_start;
    size_t spec_llm_end;
    char *spec_llm_raw;
    char *spec_llm_revised;
    const char *spec_llm_status;
    double spec_llm_seconds;

    /* Final global LLM handoff (keeps asr_pp_session single-threaded in llm_worker) */
    int final_llm_pending;
    int final_llm_done;
    char *final_llm_raw;
    char *final_llm_revised;
    const char *final_llm_status;
    double final_llm_seconds;

    /* Lifecycle flags */
    int finishing;
    int llm_shutdown;
    atomic_int aborting;
    atomic_int spec_cancel;
};

static double pipe_monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static struct json_object *default_ct2vk_asr(const struct asr_config *config,
                                             const unsigned char *pcm, size_t pcm_bytes,
                                             const char **failure, char *error, size_t error_cap,
                                             void *user_ctx) {
    (void)user_ctx;
    return asr_ct2vk_transcribe_buf(config, pcm, pcm_bytes, failure, error, error_cap);
}

static double frame_rms_s16le(const unsigned char *frame) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < PIPE_FRAME_SAMPLES; i++) {
        int16_t s = (int16_t)((uint16_t)frame[2 * i] | ((uint16_t)frame[2 * i + 1] << 8));
        sum_sq += (double)s * (double)s;
    }
    return sqrt(sum_sq / (double)PIPE_FRAME_SAMPLES);
}

static size_t align_even(size_t n) {
    return n & ~(size_t)1u;
}

static size_t find_energy_valley_byte(const struct vad_state *v, size_t min_byte, size_t max_byte) {
    size_t cap = sizeof(v->hist_rms) / sizeof(v->hist_rms[0]);
    if (v->hist_count < SEG_VALLEY_WINDOW_FRAMES) return align_even(max_byte);

    double best_energy = 1e30;
    size_t best_byte = max_byte;
    size_t total = v->hist_count;
    size_t oldest = (v->hist_head + cap - total) % cap;

    for (size_t i = 0; i + SEG_VALLEY_WINDOW_FRAMES <= total; i++) {
        double sum = 0.0;
        size_t mid_idx = (oldest + i + SEG_VALLEY_WINDOW_FRAMES / 2u) % cap;
        size_t b = v->hist_byte[mid_idx];
        if (b < min_byte || b > max_byte) continue;
        for (size_t k = 0; k < SEG_VALLEY_WINDOW_FRAMES; k++) {
            sum += v->hist_rms[(oldest + i + k) % cap];
        }
        if (sum < best_energy) {
            best_energy = sum;
            best_byte = b;
        }
    }
    return align_even(best_byte);
}

/* Must be called with p->mu held. */
static void queue_committed_piece_locked(struct dictation_pipeline *p, size_t cut_byte, int forced_cut) {
    cut_byte = align_even(cut_byte);
    if (cut_byte <= p->commit_byte || cut_byte > p->pcm_len) return;
    if (p->piece_count >= PIPE_MAX_PIECES) return;

    struct pipe_piece *pc = &p->pieces[p->piece_count++];
    memset(pc, 0, sizeof(*pc));
    pc->start_byte = p->commit_byte;
    pc->end_byte = cut_byte;
    pc->forced_cut = forced_cut;
    pc->state = PIECE_QUEUED;

    p->commit_byte = cut_byte;
    p->vad.open_start_byte = cut_byte;
    p->vad.open_speech_ms = 0;
    p->vad.silence_ms = 0;
    p->vad.consec_speech_frames = 0;
    p->vad.spec_last_speech_byte = cut_byte;
    p->vad.spec_triggers_in_seg = 0;

    /* Invalidate any speculative state belonging to the previous uncommitted span. */
    atomic_store(&p->spec_cancel, 1);
    p->spec_req_end = 0;
    p->spec_llm_wanted_gen = 0;

    pthread_cond_signal(&p->asr_cv);
}

/* Must be called with p->mu held. */
static void process_vad_frame_locked(struct dictation_pipeline *p, const unsigned char *frame) {
    struct vad_state *v = &p->vad;
    double rms = frame_rms_s16le(frame);
    v->processed_bytes += PIPE_FRAME_BYTES;

    /* Record frame in valley history ring */
    size_t cap = sizeof(v->hist_rms) / sizeof(v->hist_rms[0]);
    v->hist_rms[v->hist_head] = rms;
    v->hist_byte[v->hist_head] = v->processed_bytes;
    v->hist_head = (v->hist_head + 1u) % cap;
    if (v->hist_count < cap) v->hist_count++;

    double speech_thresh = v->noise_rms * VAD_SPEECH_RATIO;
    if (speech_thresh < VAD_SPEECH_FLOOR) speech_thresh = VAD_SPEECH_FLOOR;

    if (rms >= speech_thresh) {
        v->consec_speech_frames++;
        if (v->consec_speech_frames >= VAD_RESUME_MIN_FRAMES) {
            v->open_speech_ms += PIPE_FRAME_MS;
            v->silence_ms = 0;
            v->last_speech_byte = v->processed_bytes;
            /* If user clearly resumed speaking after a speculative pause, abort stale speculative LLM. */
            if (p->spec_llm_running && v->processed_bytes > p->spec_asr_end) {
                atomic_store(&p->spec_cancel, 1);
            }
        }
    } else {
        v->consec_speech_frames = 0;
        v->silence_ms += PIPE_FRAME_MS;
        if (rms < v->noise_rms) {
            v->noise_rms = 0.85 * v->noise_rms + 0.15 * rms;
        } else {
            v->noise_rms = 0.97 * v->noise_rms + 0.03 * rms;
        }
        if (v->noise_rms < VAD_NOISE_MIN) v->noise_rms = VAD_NOISE_MIN;
        if (v->noise_rms > VAD_NOISE_MAX) v->noise_rms = VAD_NOISE_MAX;
    }

    if (p->finishing || atomic_load(&p->aborting)) return;

    size_t open_bytes = (v->processed_bytes > p->commit_byte)
                            ? (v->processed_bytes - p->commit_byte)
                            : 0;
    uint32_t open_ms = (uint32_t)((open_bytes * 1000u) / PIPE_BYTES_PER_SEC);

    /* 1. Natural-pause piece commit (>=8s + >=480ms pause, or >=4.5s + >=900ms clear pause) */
    int pause_commit = (open_ms >= SEG_MIN_COMMIT_MS && v->silence_ms >= SEG_COMMIT_PAUSE_MS) ||
                       (open_ms >= SEG_LONG_PAUSE_MIN_MS && v->silence_ms >= SEG_LONG_PAUSE_MS);
    if (pause_commit &&
        v->open_speech_ms >= SEG_COMMIT_MIN_SPEECH_MS &&
        p->piece_count + 1u < PIPE_MAX_PIECES) {
        size_t silence_bytes = (size_t)v->silence_ms * (PIPE_BYTES_PER_SEC / 1000u);
        size_t pad_bytes = (size_t)SEG_PAUSE_PAD_MS * (PIPE_BYTES_PER_SEC / 1000u);
        size_t cut_byte = v->processed_bytes;
        if (silence_bytes > pad_bytes * 2u) {
            cut_byte = v->processed_bytes - (silence_bytes / 2u);
        } else if (silence_bytes > pad_bytes) {
            cut_byte = v->processed_bytes - pad_bytes;
        }
        if (cut_byte > p->commit_byte + (PIPE_BYTES_PER_SEC * 2u)) {
            queue_committed_piece_locked(p, cut_byte, 0);
            return;
        }
    }

    /* 2. Long continuous speech forced energy-valley commit (>= 26s) */
    if (open_ms >= SEG_MAX_COMMIT_MS &&
        v->open_speech_ms >= SEG_COMMIT_MIN_SPEECH_MS &&
        p->piece_count + 1u < PIPE_MAX_PIECES) {
        size_t min_cut = p->commit_byte + (PIPE_BYTES_PER_SEC * 18u);
        size_t max_cut = v->processed_bytes;
        size_t cut_byte = find_energy_valley_byte(v, min_cut, max_cut);
        if (cut_byte > p->commit_byte + (PIPE_BYTES_PER_SEC * 2u)) {
            queue_committed_piece_locked(p, cut_byte, 1);
            return;
        }
    }

    /* 3. Short/trailing-segment speculative pause snapshot (>= 1.8s audio + >= 500ms pause) */
    if (open_ms >= SPEC_MIN_AUDIO_MS &&
        open_ms < SEG_MIN_COMMIT_MS &&
        v->open_speech_ms >= SPEC_MIN_SPEECH_MS &&
        v->silence_ms >= SPEC_PAUSE_MS &&
        v->last_speech_byte > v->spec_last_speech_byte &&
        v->spec_triggers_in_seg < SPEC_MAX_PER_SEG) {
        v->spec_last_speech_byte = v->last_speech_byte;
        v->spec_triggers_in_seg++;
        p->spec_req_gen++;
        p->spec_req_end = align_even(v->processed_bytes);
        pthread_cond_signal(&p->asr_cv);
    }
}

static void extract_asr_metrics(struct json_object *res, double *enc_ms, double *dec_ms,
                                double *tot_ms, int64_t *tokens) {
    struct json_object *m = asr_json_field(res, "metrics");
    if (!m) return;
    struct json_object *v = NULL;
    if ((v = asr_json_field(m, "engine_encode_ms")) != NULL) *enc_ms = json_object_get_double(v);
    if ((v = asr_json_field(m, "engine_decode_ms")) != NULL) *dec_ms = json_object_get_double(v);
    if ((v = asr_json_field(m, "engine_total_ms")) != NULL) *tot_ms = json_object_get_double(v);
    if ((v = asr_json_field(m, "tokens")) != NULL) *tokens = json_object_get_int64(v);
}

static void *asr_worker_main(void *arg) {
    struct dictation_pipeline *p = (struct dictation_pipeline *)arg;
    pthread_mutex_lock(&p->mu);

    while (!atomic_load(&p->aborting)) {
        /* Priority 1: find next queued committed piece */
        size_t job_idx = PIPE_MAX_PIECES;
        for (size_t i = 0; i < p->piece_count; i++) {
            if (p->pieces[i].state == PIECE_QUEUED) {
                job_idx = i;
                break;
            }
        }

        if (job_idx < PIPE_MAX_PIECES) {
            struct pipe_piece *pc = &p->pieces[job_idx];
            pc->state = PIECE_ASR_RUNNING;
            size_t start = pc->start_byte;
            size_t len = pc->end_byte - pc->start_byte;
            unsigned char *slice = (unsigned char *)malloc(len);
            if (slice) memcpy(slice, p->pcm_buf + start, len);
            pthread_mutex_unlock(&p->mu);

            double t0 = pipe_monotonic_seconds();
            const char *failure = "provider";
            char err[256] = "";
            struct json_object *res = NULL;
            if (!slice) {
                failure = "encode";
                snprintf(err, sizeof(err), "Out of memory copying PCM segment");
            } else {
                res = p->asr_fn(&p->config, slice, len, &failure, err, sizeof(err), p->asr_ctx);
                free(slice);
            }
            double elapsed = pipe_monotonic_seconds() - t0;

            pthread_mutex_lock(&p->mu);
            pc = &p->pieces[job_idx];
            pc->asr_seconds = elapsed;
            if (!res) {
                pc->state = PIECE_ASR_ERR;
                pc->err_failure = failure;
                snprintf(pc->err_msg, sizeof(pc->err_msg), "%s", err);
            } else {
                const char *txt = asr_json_string(res, "text");
                pc->raw_text = strdup(txt ? txt : "");
                extract_asr_metrics(res, &pc->engine_encode_ms, &pc->engine_decode_ms,
                                    &pc->engine_total_ms, &pc->tokens);
                json_object_put(res);
                pc->state = PIECE_ASR_DONE;
            }
            pthread_cond_broadcast(&p->done_cv);
            continue;
        }

        /* Priority 2: speculative pause snapshot (only while still recording) */
        if (!p->finishing && p->spec_req_end > p->commit_byte &&
            p->spec_req_gen != p->spec_asr_gen) {
            size_t start = p->commit_byte;
            size_t end = p->spec_req_end;
            uint64_t gen = p->spec_req_gen;
            if (end > p->pcm_len) end = align_even(p->pcm_len);
            size_t len = (end > start) ? (end - start) : 0;
            unsigned char *slice = len ? (unsigned char *)malloc(len) : NULL;
            if (slice) memcpy(slice, p->pcm_buf + start, len);
            pthread_mutex_unlock(&p->mu);

            double t0 = pipe_monotonic_seconds();
            const char *failure = "";
            char err[256] = "";
            struct json_object *res = NULL;
            if (slice) {
                res = p->asr_fn(&p->config, slice, len, &failure, err, sizeof(err), p->asr_ctx);
                free(slice);
            }
            double elapsed = pipe_monotonic_seconds() - t0;

            pthread_mutex_lock(&p->mu);
            if (res) {
                if (!atomic_load(&p->aborting) && p->commit_byte == start &&
                    p->spec_req_gen == gen) {
                    const char *txt = asr_json_string(res, "text");
                    free(p->spec_asr_text);
                    p->spec_asr_text = strdup(txt ? txt : "");
                    p->spec_asr_start = start;
                    p->spec_asr_end = end;
                    p->spec_asr_gen = gen;
                    p->spec_asr_seconds = elapsed;
                    p->spec_engine_encode_ms = 0.0;
                    p->spec_engine_decode_ms = 0.0;
                    p->spec_engine_total_ms = 0.0;
                    p->spec_tokens = 0;
                    extract_asr_metrics(res, &p->spec_engine_encode_ms, &p->spec_engine_decode_ms,
                                        &p->spec_engine_total_ms, &p->spec_tokens);

                    /* Kick speculative LLM only on single-segment short speech; multi-segment
                       dictations run one global LLM consolidation pass after key release. */
                    if (p->piece_count == 0 && p->config.postprocess.enabled &&
                        p->spec_asr_text && p->spec_asr_text[0] &&
                        p->vad.last_speech_byte <= end) {
                        p->spec_llm_wanted_gen = gen;
                        pthread_cond_signal(&p->llm_cv);
                    }
                }
                json_object_put(res);
            } else if (p->spec_req_gen == gen) {
                /* Do not retry failed speculative snapshot on the same gen */
                p->spec_asr_gen = gen;
            }
            pthread_cond_broadcast(&p->done_cv);
            continue;
        }

        if (p->finishing) break;
        pthread_cond_wait(&p->asr_cv, &p->mu);
    }

    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static void *llm_worker_main(void *arg) {
    struct dictation_pipeline *p = (struct dictation_pipeline *)arg;
    struct asr_pp_session sess;
    asr_pp_session_init(&sess, &p->config.postprocess);

    pthread_mutex_lock(&p->mu);
    while (!atomic_load(&p->aborting)) {
        /* Priority 1: single-shot global revision requested by dictation_pipeline_finish() */
        if (p->final_llm_pending) {
            p->final_llm_pending = 0;
            char *raw = p->final_llm_raw ? strdup(p->final_llm_raw) : strdup("");
            pthread_mutex_unlock(&p->mu);

            char *out = (char *)malloc(PIPE_OUT_TEXT_CAP);
            const char *status = "bypass_empty";
            double elapsed = 0.0;
            if (out) {
                out[0] = '\0';
                if (raw && raw[0]) {
                    asr_pp_session_revise_turn(&sess, raw, 0, &p->aborting,
                                               out, PIPE_OUT_TEXT_CAP, &status, &elapsed);
                }
            }
            free(raw);

            pthread_mutex_lock(&p->mu);
            free(p->final_llm_revised);
            p->final_llm_revised = out ? strdup(out) : strdup("");
            free(out);
            p->final_llm_status = status;
            p->final_llm_seconds = elapsed;
            p->final_llm_done = 1;
            pthread_cond_broadcast(&p->done_cv);
            continue;
        }

        /* Priority 2: speculative LLM preview (only on single-segment short speech) */
        if (!p->llm_shutdown && !p->final_llm_done && p->piece_count == 0 &&
            p->spec_llm_wanted_gen > 0 &&
            p->spec_llm_wanted_gen != p->spec_llm_done_gen &&
            p->spec_asr_text && p->spec_asr_text[0]) {
            uint64_t gen = p->spec_llm_wanted_gen;
            size_t start = p->spec_asr_start;
            size_t end = p->spec_asr_end;
            char *raw = strdup(p->spec_asr_text);
            p->spec_llm_running = 1;
            p->spec_llm_running_gen = gen;
            atomic_store(&p->spec_cancel, 0);
            pthread_mutex_unlock(&p->mu);

            char *out = (char *)malloc(PIPE_OUT_TEXT_CAP);
            const char *status = "fallback_oom";
            double elapsed = 0.0;
            int accepted = 0;
            if (out && raw) {
                out[0] = '\0';
                accepted = asr_pp_session_revise_turn(&sess, raw, 1, &p->spec_cancel,
                                                      out, PIPE_OUT_TEXT_CAP, &status, &elapsed);
            }

            pthread_mutex_lock(&p->mu);
            p->spec_llm_running = 0;
            p->spec_llm_done_gen = gen;
            if (accepted && out && !atomic_load(&p->spec_cancel) && !atomic_load(&p->aborting) &&
                p->piece_count == 0 && p->commit_byte == start && p->spec_asr_gen == gen) {
                free(p->spec_llm_raw);
                free(p->spec_llm_revised);
                p->spec_llm_start = start;
                p->spec_llm_end = end;
                p->spec_llm_raw = raw;
                p->spec_llm_revised = strdup(out);
                p->spec_llm_status = status;
                p->spec_llm_seconds = elapsed;
                raw = NULL;
            }
            free(raw);
            free(out);
            pthread_cond_broadcast(&p->done_cv);
            continue;
        }

        if (p->llm_shutdown) break;
        pthread_cond_wait(&p->llm_cv, &p->mu);
    }

    pthread_mutex_unlock(&p->mu);
    asr_pp_session_destroy(&sess);
    return NULL;
}

static struct dictation_pipeline *pipeline_create_internal(const struct asr_config *config,
                                                           pipe_asr_fn asr_fn, void *asr_ctx) {
    if (!config) return NULL;
    struct dictation_pipeline *p = (struct dictation_pipeline *)calloc(1, sizeof(*p));
    if (!p) return NULL;

    p->config = *config;
    p->asr_fn = asr_fn ? asr_fn : default_ct2vk_asr;
    p->asr_ctx = asr_ctx;
    p->vad.noise_rms = VAD_NOISE_INIT;

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->asr_cv, NULL);
    pthread_cond_init(&p->llm_cv, NULL);
    pthread_cond_init(&p->done_cv, NULL);

    p->pcm_cap = 256u * 1024u;
    p->pcm_buf = (unsigned char *)malloc(p->pcm_cap);
    if (!p->pcm_buf) {
        dictation_pipeline_destroy(p);
        return NULL;
    }

    if (pthread_create(&p->asr_thread, NULL, asr_worker_main, p) != 0) {
        dictation_pipeline_destroy(p);
        return NULL;
    }
    p->asr_thread_started = 1;

    if (p->config.postprocess.enabled) {
        if (pthread_create(&p->llm_thread, NULL, llm_worker_main, p) != 0) {
            dictation_pipeline_destroy(p);
            return NULL;
        }
        p->llm_thread_started = 1;
    }
    return p;
}

struct dictation_pipeline *dictation_pipeline_create(const struct asr_config *config) {
    return pipeline_create_internal(config, default_ct2vk_asr, NULL);
}

void dictation_pipeline_feed(struct dictation_pipeline *p, const unsigned char *pcm, size_t len) {
    if (!p || !pcm || len == 0) return;

    pthread_mutex_lock(&p->mu);
    if (p->finishing || atomic_load(&p->aborting)) {
        pthread_mutex_unlock(&p->mu);
        return;
    }

    size_t copy_len = len;
    if (p->pcm_len >= PIPE_MAX_PCM_BYTES) {
        pthread_mutex_unlock(&p->mu);
        return;
    }
    if (copy_len > PIPE_MAX_PCM_BYTES - p->pcm_len) {
        copy_len = PIPE_MAX_PCM_BYTES - p->pcm_len;
    }

    if (p->pcm_len + copy_len > p->pcm_cap) {
        size_t next_cap = p->pcm_cap * 2u;
        while (next_cap < p->pcm_len + copy_len) next_cap *= 2u;
        if (next_cap > PIPE_MAX_PCM_BYTES) next_cap = PIPE_MAX_PCM_BYTES;
        unsigned char *next = (unsigned char *)realloc(p->pcm_buf, next_cap);
        if (!next) {
            pthread_mutex_unlock(&p->mu);
            return;
        }
        p->pcm_buf = next;
        p->pcm_cap = next_cap;
    }

    memcpy(p->pcm_buf + p->pcm_len, pcm, copy_len);
    p->pcm_len += copy_len;

    /* Feed 20 ms frames to VAD */
    size_t off = 0;
    while (off < copy_len) {
        size_t need = PIPE_FRAME_BYTES - p->vad.rem_len;
        size_t take = (copy_len - off < need) ? (copy_len - off) : need;
        memcpy(p->vad.rem + p->vad.rem_len, pcm + off, take);
        p->vad.rem_len += take;
        off += take;
        if (p->vad.rem_len == PIPE_FRAME_BYTES) {
            process_vad_frame_locked(p, p->vad.rem);
            p->vad.rem_len = 0;
        }
    }

    pthread_mutex_unlock(&p->mu);
}

struct json_object *dictation_pipeline_finish(struct dictation_pipeline *p,
                                              const char **failure,
                                              char *error, size_t error_cap) {
    if (!p) {
        *failure = "provider";
        snprintf(error, error_cap, "Overlap pipeline not initialized");
        return NULL;
    }

    double t_release = pipe_monotonic_seconds();

    pthread_mutex_lock(&p->mu);
    p->finishing = 1;
    pthread_cond_broadcast(&p->asr_cv);

    /* Wait for asr_worker to finish any in-flight committed piece or speculative ASR */
    pthread_mutex_unlock(&p->mu);
    if (p->asr_thread_started) {
        pthread_join(p->asr_thread, NULL);
        p->asr_thread_started = 0;
    }

    pthread_mutex_lock(&p->mu);

    /* Check if any committed piece failed ASR */
    for (size_t i = 0; i < p->piece_count; i++) {
        if (p->pieces[i].state == PIECE_ASR_ERR) {
            *failure = p->pieces[i].err_failure ? p->pieces[i].err_failure : "provider";
            snprintf(error, error_cap, "%s",
                     p->pieces[i].err_msg[0] ? p->pieces[i].err_msg : "Background ct2vk segment failed");
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
    }

    size_t total_even = align_even(p->pcm_len);
    size_t tail_start = p->commit_byte;
    size_t tail_len = (total_even > tail_start) ? (total_even - tail_start) : 0;

    int spec_asr_hit = 0;
    int spec_llm_hit = 0;
    int tail_skipped_silent = 0;
    double post_asr_s = 0.0;
    double post_llm_s = 0.0;
    double sum_enc_ms = 0.0, sum_dec_ms = 0.0, sum_tot_ms = 0.0;
    int64_t sum_tokens = 0;

    char *tail_raw = NULL;
    const char *tail_pp_status = "bypass_empty";

    /* Decide how to handle the uncommitted tail [tail_start .. total_even) */
    int tail_has_speech = (p->vad.open_speech_ms > 0) || (p->vad.last_speech_byte > tail_start);
    if (tail_len < TAIL_MIN_BYTES || (p->piece_count > 0 && !tail_has_speech)) {
        tail_skipped_silent = 1;
        tail_raw = strdup("");
    } else if (p->spec_asr_gen > 0 &&
               p->spec_asr_start == tail_start &&
               p->spec_asr_end > tail_start &&
               p->vad.last_speech_byte <= p->spec_asr_end &&
               p->spec_asr_text != NULL) {
        /* Speculative ASR hit: user paused, we already transcribed up to the pause,
           and no new speech occurred after the pause! */
        spec_asr_hit = 1;
        tail_raw = strdup(p->spec_asr_text);
        sum_enc_ms += p->spec_engine_encode_ms;
        sum_dec_ms += p->spec_engine_decode_ms;
        sum_tot_ms += p->spec_engine_total_ms;
        sum_tokens += p->spec_tokens;
    } else {
        /* User spoke more after the pause (or no speculative snapshot): abort stale
           speculative LLM so it doesn't hold the HTTP/2 connection, then run ct2vk on tail. */
        if (p->spec_llm_running && p->vad.last_speech_byte > p->spec_asr_end) {
            atomic_store(&p->spec_cancel, 1);
        }
        unsigned char *slice = (unsigned char *)malloc(tail_len);
        if (slice) memcpy(slice, p->pcm_buf + tail_start, tail_len);
        pthread_mutex_unlock(&p->mu);

        double t_asr0 = pipe_monotonic_seconds();
        struct json_object *res = NULL;
        if (!slice) {
            *failure = "encode";
            snprintf(error, error_cap, "Out of memory copying trailing PCM");
        } else {
            res = p->asr_fn(&p->config, slice, tail_len, failure, error, error_cap, p->asr_ctx);
            free(slice);
        }
        post_asr_s = pipe_monotonic_seconds() - t_asr0;

        if (!res) return NULL;

        const char *txt = asr_json_string(res, "text");
        tail_raw = strdup(txt ? txt : "");
        extract_asr_metrics(res, &sum_enc_ms, &sum_dec_ms, &sum_tot_ms, &sum_tokens);
        json_object_put(res);

        pthread_mutex_lock(&p->mu);
    }

    /* Stitch all raw ASR pieces + trailing piece before global LLM consolidation.
       Forced energy-valley cuts strip their artificial chunk-EOF period and insert
       a single space so adjacent CJK characters never fuse across a mid-speech cut. */
    char *full_raw = (char *)malloc(PIPE_OUT_TEXT_CAP);
    if (!full_raw) {
        p->llm_shutdown = 1;
        pthread_cond_broadcast(&p->llm_cv);
        pthread_mutex_unlock(&p->mu);
        if (p->llm_thread_started) {
            pthread_join(p->llm_thread, NULL);
            p->llm_thread_started = 0;
        }
        free(tail_raw);
        *failure = "provider";
        snprintf(error, error_cap, "Out of memory assembling raw transcript");
        return NULL;
    }
    full_raw[0] = '\0';

    int prev_forced_cut = 0;
    for (size_t i = 0; i < p->piece_count; i++) {
        const char *seg = p->pieces[i].raw_text;
        sum_enc_ms += p->pieces[i].engine_encode_ms;
        sum_dec_ms += p->pieces[i].engine_decode_ms;
        sum_tot_ms += p->pieces[i].engine_total_ms;
        sum_tokens += p->pieces[i].tokens;
        if (!seg || !seg[0]) continue;

        int has_later_text = (tail_raw && tail_raw[0] != '\0');
        for (size_t j = i + 1; !has_later_text && j < p->piece_count; j++) {
            if (p->pieces[j].raw_text && p->pieces[j].raw_text[0]) has_later_text = 1;
        }
        int strip_end = p->pieces[i].forced_cut && has_later_text;
        asr_stitch_raw_segment(full_raw, PIPE_OUT_TEXT_CAP, seg, prev_forced_cut, strip_end);
        prev_forced_cut = strip_end;
    }
    if (tail_raw && tail_raw[0]) {
        asr_stitch_raw_segment(full_raw, PIPE_OUT_TEXT_CAP, tail_raw, prev_forced_cut, 0);
    }

    char *final_text = NULL;
    const char *overall_pp_status = tail_pp_status;
    const char *pp_mode = "disabled";

    if (p->config.postprocess.enabled) {
        double t_llm0 = pipe_monotonic_seconds();
        pp_mode = "global";

        if (full_raw[0]) {
            /* Single-segment short speech can reuse a speculative pause LLM preview. */
            if (p->piece_count == 0) {
                while (p->spec_llm_running &&
                       p->spec_asr_text &&
                       strcmp(p->spec_asr_text, full_raw) == 0 &&
                       !atomic_load(&p->spec_cancel) &&
                       !atomic_load(&p->aborting)) {
                    pthread_cond_wait(&p->done_cv, &p->mu);
                }
            }

            if (p->piece_count == 0 &&
                p->spec_llm_revised && p->spec_llm_raw &&
                p->spec_llm_start == tail_start &&
                strcmp(p->spec_llm_raw, full_raw) == 0) {
                spec_llm_hit = 1;
                pp_mode = "speculative_hit";
                final_text = strdup(p->spec_llm_revised);
                overall_pp_status = "speculative_hit";
            } else {
                /* Cancel any unrelated speculative preview and run one global LLM pass. */
                if (p->spec_llm_running) atomic_store(&p->spec_cancel, 1);
                p->spec_llm_wanted_gen = 0;
                free(p->final_llm_raw);
                p->final_llm_raw = strdup(full_raw);
                p->final_llm_done = 0;
                p->final_llm_pending = 1;
                pthread_cond_signal(&p->llm_cv);

                while (!p->final_llm_done && !atomic_load(&p->aborting)) {
                    pthread_cond_wait(&p->done_cv, &p->mu);
                }
                final_text = strdup(p->final_llm_revised ? p->final_llm_revised : full_raw);
                overall_pp_status = p->final_llm_status ? p->final_llm_status : "ok";
            }
        } else {
            final_text = strdup("");
            overall_pp_status = "bypass_empty";
        }

        post_llm_s = pipe_monotonic_seconds() - t_llm0;
    } else {
        final_text = strdup(full_raw);
    }

    /* Shut down LLM worker cleanly */
    p->llm_shutdown = 1;
    pthread_cond_broadcast(&p->llm_cv);
    pthread_mutex_unlock(&p->mu);

    if (p->llm_thread_started) {
        pthread_join(p->llm_thread, NULL);
        p->llm_thread_started = 0;
    }

    free(tail_raw);
    free(full_raw);
    if (!final_text) {
        *failure = "provider";
        snprintf(error, error_cap, "Out of memory assembling final text");
        return NULL;
    }

    double total_after_release = pipe_monotonic_seconds() - t_release;

    struct json_object *result = json_object_new_object();
    json_object_object_add(result, "type", json_object_new_string("final"));
    json_object_object_add(result, "text", json_object_new_string(final_text));
    free(final_text);

    struct json_object *metrics = json_object_new_object();
    json_object_object_add(metrics, "codec", json_object_new_string("pcm16le-16k-uds"));
    json_object_object_add(metrics, "overlap_enabled", json_object_new_boolean(1));
    json_object_object_add(metrics, "pcm_bytes", json_object_new_int64((int64_t)total_even));
    json_object_object_add(metrics, "pieces_committed", json_object_new_int64((int64_t)p->piece_count));
    json_object_object_add(metrics, "tail_bytes", json_object_new_int64((int64_t)tail_len));
    json_object_object_add(metrics, "tail_skipped_silent", json_object_new_boolean(tail_skipped_silent));
    json_object_object_add(metrics, "speculative_asr_hit", json_object_new_boolean(spec_asr_hit));
    json_object_object_add(metrics, "speculative_llm_hit", json_object_new_boolean(spec_llm_hit));
    json_object_object_add(metrics, "request_seconds", json_object_new_double(post_asr_s));
    json_object_object_add(metrics, "postprocess_seconds", json_object_new_double(post_llm_s));
    json_object_object_add(metrics, "total_after_release_seconds", json_object_new_double(total_after_release));
    json_object_object_add(metrics, "engine_encode_ms", json_object_new_double(sum_enc_ms));
    json_object_object_add(metrics, "engine_decode_ms", json_object_new_double(sum_dec_ms));
    json_object_object_add(metrics, "engine_total_ms", json_object_new_double(sum_tot_ms));
    json_object_object_add(metrics, "tokens", json_object_new_int64(sum_tokens));
    if (p->config.postprocess.enabled) {
        json_object_object_add(metrics, "postprocess_mode", json_object_new_string(pp_mode));
        json_object_object_add(metrics, "postprocess_status", json_object_new_string(overall_pp_status));
        json_object_object_add(metrics, "postprocess_model", json_object_new_string(p->config.postprocess.model));
    }
    json_object_object_add(result, "metrics", metrics);
    return result;
}

void dictation_pipeline_destroy(struct dictation_pipeline *p) {
    if (!p) return;

    pthread_mutex_lock(&p->mu);
    atomic_store(&p->aborting, 1);
    atomic_store(&p->spec_cancel, 1);
    p->finishing = 1;
    p->llm_shutdown = 1;
    pthread_cond_broadcast(&p->asr_cv);
    pthread_cond_broadcast(&p->llm_cv);
    pthread_cond_broadcast(&p->done_cv);
    pthread_mutex_unlock(&p->mu);

    if (p->asr_thread_started) pthread_join(p->asr_thread, NULL);
    if (p->llm_thread_started) pthread_join(p->llm_thread, NULL);

    free(p->pcm_buf);
    for (size_t i = 0; i < p->piece_count; i++) {
        free(p->pieces[i].raw_text);
    }
    free(p->spec_asr_text);
    free(p->spec_llm_raw);
    free(p->spec_llm_revised);
    free(p->final_llm_raw);
    free(p->final_llm_revised);

    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->asr_cv);
    pthread_cond_destroy(&p->llm_cv);
    pthread_cond_destroy(&p->done_cv);
    free(p);
}

/* ---------------- Offline Deterministic Self-Tests ---------------- */

struct mock_asr_ctx {
    atomic_int calls;
};

static struct json_object *mock_asr_fn(const struct asr_config *config,
                                       const unsigned char *pcm, size_t pcm_bytes,
                                       const char **failure, char *error, size_t error_cap,
                                       void *user_ctx) {
    (void)config; (void)pcm; (void)failure; (void)error; (void)error_cap;
    struct mock_asr_ctx *ctx = (struct mock_asr_ctx *)user_ctx;
    int n = atomic_fetch_add(&ctx->calls, 1) + 1;

    char txt[64];
    snprintf(txt, sizeof(txt), "seg%d(%zus)", n, pcm_bytes / PIPE_BYTES_PER_SEC);
    struct json_object *res = json_object_new_object();
    json_object_object_add(res, "type", json_object_new_string("final"));
    json_object_object_add(res, "text", json_object_new_string(txt));
    struct json_object *m = json_object_new_object();
    json_object_object_add(m, "engine_total_ms", json_object_new_double(10.0));
    json_object_object_add(m, "tokens", json_object_new_int64(4));
    json_object_object_add(res, "metrics", m);
    return res;
}

static void feed_synth_ms(struct dictation_pipeline *p, uint32_t ms, int16_t amp) {
    unsigned char frame[PIPE_FRAME_BYTES];
    for (size_t i = 0; i < PIPE_FRAME_SAMPLES; i++) {
        int16_t s = (i & 1u) ? amp : (int16_t)-amp;
        frame[2 * i] = (unsigned char)(s & 0xff);
        frame[2 * i + 1] = (unsigned char)((s >> 8) & 0xff);
    }
    uint32_t frames = ms / PIPE_FRAME_MS;
    for (uint32_t f = 0; f < frames; f++) {
        dictation_pipeline_feed(p, frame, sizeof(frame));
    }
}

static void sleep_ms(long ms) {
    struct timespec ts = { .tv_sec = ms / 1000, .tv_nsec = (ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

static struct json_object *mock_cjk_asr_fn(const struct asr_config *config,
                                           const unsigned char *pcm, size_t pcm_bytes,
                                           const char **failure, char *error, size_t error_cap,
                                           void *user_ctx) {
    (void)config; (void)pcm; (void)pcm_bytes; (void)failure; (void)error; (void)error_cap;
    struct mock_asr_ctx *ctx = (struct mock_asr_ctx *)user_ctx;
    int n = atomic_fetch_add(&ctx->calls, 1) + 1;

    const char *txt = (n == 1) ? "三十六兆。" : "的采样率。";
    struct json_object *res = json_object_new_object();
    json_object_object_add(res, "type", json_object_new_string("final"));
    json_object_object_add(res, "text", json_object_new_string(txt));
    return res;
}

int dictation_pipeline_self_test(void) {
    int failed = 0;
    struct asr_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.kind = ASR_PROVIDER_CT2VK;
    cfg.overlap = 1;

    /* Test 1: Short speech (3s) + 600ms pause + 1-frame key click => speculative ASR hit (0 post-stop ASR) */
    {
        struct mock_asr_ctx ctx = { .calls = 0 };
        struct dictation_pipeline *p = pipeline_create_internal(&cfg, mock_asr_fn, &ctx);
        feed_synth_ms(p, 3000, 4000);  /* 3s speech */
        feed_synth_ms(p, 600, 30);     /* 600ms pause triggers spec */
        sleep_ms(40);                  /* let mock worker complete spec */
        feed_synth_ms(p, 20, 5000);    /* 1-frame Right-Alt key release click must NOT invalidate spec */
        feed_synth_ms(p, 60, 30);

        const char *fail = "";
        char err[128] = "";
        struct json_object *res = dictation_pipeline_finish(p, &fail, err, sizeof(err));
        struct json_object *m = res ? asr_json_field(res, "metrics") : NULL;
        struct json_object *hit = m ? asr_json_field(m, "speculative_asr_hit") : NULL;
        failed |= !res || !hit || !json_object_get_boolean(hit) || atomic_load(&ctx.calls) != 1;
        if (res) json_object_put(res);
        dictation_pipeline_destroy(p);
    }

    /* Test 2: Long speech with natural pause (9s speech + 600ms pause + 3s speech) => 1 committed piece + 3s tail */
    {
        struct mock_asr_ctx ctx = { .calls = 0 };
        struct dictation_pipeline *p = pipeline_create_internal(&cfg, mock_asr_fn, &ctx);
        feed_synth_ms(p, 9000, 4000);
        feed_synth_ms(p, 600, 20);
        sleep_ms(40);
        feed_synth_ms(p, 3000, 4000);

        const char *fail = "";
        char err[128] = "";
        struct json_object *res = dictation_pipeline_finish(p, &fail, err, sizeof(err));
        struct json_object *m = res ? asr_json_field(res, "metrics") : NULL;
        struct json_object *pc = m ? asr_json_field(m, "pieces_committed") : NULL;
        const char *txt = res ? asr_json_string(res, "text") : "";
        failed |= !res || !pc || json_object_get_int64(pc) != 1 ||
                  !strstr(txt, "seg1") || !strstr(txt, "seg2");
        if (res) json_object_put(res);
        dictation_pipeline_destroy(p);
    }

    /* Test 3: Continuous non-stop 27s speech (energy valley at 23s) => forced valley commit + seam cleanup */
    {
        struct mock_asr_ctx ctx = { .calls = 0 };
        struct dictation_pipeline *p = pipeline_create_internal(&cfg, mock_cjk_asr_fn, &ctx);
        feed_synth_ms(p, 23000, 4000);
        feed_synth_ms(p, 200, 600);    /* lower-energy valley (still > speech thresh so no pause) */
        feed_synth_ms(p, 4000, 4000);
        sleep_ms(40);

        const char *fail = "";
        char err[128] = "";
        struct json_object *res = dictation_pipeline_finish(p, &fail, err, sizeof(err));
        struct json_object *m = res ? asr_json_field(res, "metrics") : NULL;
        struct json_object *pc = m ? asr_json_field(m, "pieces_committed") : NULL;
        const char *txt = res ? asr_json_string(res, "text") : "";
        failed |= !res || !pc || json_object_get_int64(pc) != 1 ||
                  strcmp(txt, "三十六兆 的采样率。") != 0;
        if (res) json_object_put(res);
        dictation_pipeline_destroy(p);
    }

    if (!failed) puts("Pipeline self-tests passed: VAD pause/valley commit, seam cleanup, speculative hit, key-click immunity");
    return failed;
}
