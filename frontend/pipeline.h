#ifndef EIPI10_ASR_PIPELINE_H
#define EIPI10_ASR_PIPELINE_H

#include "asr_provider.h"
#include <json-c/json.h>
#include <stddef.h>

struct dictation_pipeline;

/* Creates an in-speech overlapped dictation pipeline (VAD segmenter +
   background local ct2vk worker + optional multi-turn LLM revision worker).
   Returns NULL on allocation/thread error (caller should fall back to batch). */
struct dictation_pipeline *dictation_pipeline_create(const struct asr_config *config);

/* Feeds newly captured 16 kHz mono PCM16LE bytes from the recording loop.
   Non-blocking and O(n) in-memory copy + integer frame RMS; never performs
   socket/HTTP I/O on the caller thread. */
void dictation_pipeline_feed(struct dictation_pipeline *p, const unsigned char *pcm, size_t len);

/* Called after key release & microphone drain. Finalizes any trailing audio
   and returns the normalized result JSON {"type":"final","text":...,"metrics":...},
   or NULL on fatal ASR error (setting *failure and error). */
struct json_object *dictation_pipeline_finish(struct dictation_pipeline *p,
                                              const char **failure,
                                              char *error, size_t error_cap);

/* Cancels any in-flight work, joins worker threads, and frees all resources. */
void dictation_pipeline_destroy(struct dictation_pipeline *p);

int dictation_pipeline_self_test(void);

#endif
