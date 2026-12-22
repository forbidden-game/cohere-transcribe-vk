CC ?= cc
CFLAGS ?= -O2 -g -Wall -Wextra -Werror -std=c11
PKGS = libcurl json-c libutf8proc
CPPFLAGS += $(shell pkg-config --cflags $(PKGS))
LDLIBS += $(shell pkg-config --libs $(PKGS)) -lpthread -lm
SOURCES = client.c audio.c http_post.c postprocess.c pipeline.c asr_provider.c provider_dashscope.c provider_volc_flash.c provider_ct2vk.c events.c
HEADERS = audio.h http_post.h postprocess.h pipeline.h asr_provider.h asr_provider_internal.h events.h

all: ct2vk-dictate
ct2vk-dictate: $(SOURCES) $(HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(SOURCES) $(LDLIBS)
test: ct2vk-dictate
	./ct2vk-dictate self-test
clean:
	rm -f ct2vk-dictate
.PHONY: all test clean
