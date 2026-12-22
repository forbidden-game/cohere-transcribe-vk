#ifndef ASR_EVENTS_H
#define ASR_EVENTS_H
#include <stddef.h>

/* Dictation status stream for UI subscribers (the Omarchy shell HUD).
   A client sends "subscribe" on the control socket and then receives one JSON
   object per line; DESIGN.md documents the messages. Publishing never blocks:
   a subscriber that cannot keep up is dropped rather than stalling recording. */

/* Takes ownership of fd and immediately replays the current state to it. */
void ev_subscribe(int fd);
int ev_subscribers(void);

/* Publishes one state object. A sticky state (recording, transcribing) is also
   replayed to later subscribers; a terminal one (done, error) is not, so a UI
   that connects afterwards starts from idle instead of a stale result. */
void ev_state(int sticky, const char *format, ...) __attribute__((format(printf, 2, 3)));

/* Microphone level meter. Feed the raw PCM16LE stream exactly as it is read;
   every 40 ms of audio publishes {"level":0..1}, a dBFS-linear loudness. */
void ev_audio_begin(void);
void ev_audio(const unsigned char *pcm, size_t len);

int ev_self_test(void);
#endif
