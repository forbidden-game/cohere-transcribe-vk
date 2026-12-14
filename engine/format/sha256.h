#ifndef CT2VK_SHA256_H
#define CT2VK_SHA256_H

#include <stddef.h>
#include <stdint.h>

void ct2vk_sha256(const uint8_t* data, size_t len, uint8_t out_digest[32]);

#endif /* CT2VK_SHA256_H */
