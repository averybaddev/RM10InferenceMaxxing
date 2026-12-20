// Prepacked .rm10 binary weight format for Qwen3-4B-Instruct-2507 on Snapdragon 8 Elite.
// Designed for zero-copy mmap, 64-byte alignment, and 1-pass sequential DRAM streaming.
#pragma once
#include <stdint.h>

#define RM10_MAGIC "RM10v002"
#define RM10_MAX_LAYERS 64
#define RM10_HEADER_BYTES 4096

#define RM10_TYPE_Q4_0_4ROW 0
#define RM10_TYPE_Q4_1_4ROW 1

// 4-row interleaved Q4_0 block (32 cols x 4 rows = 128 weights, 72 bytes = 18 B / 32 w).
// qs[r*16 + i]: low nibble = w[i] + 8, high nibble = w[i + 16] + 8 (exact GGUF Q4_0 nibble order).
typedef struct __attribute__((packed)) {
  uint8_t  qs[64];
  uint16_t d[4];   // IEEE 754 binary16 scales for rows 0..3
} rm10_q40_4row_t;

// 4-row interleaved Q4_1 block (32 cols x 4 rows = 128 weights, 80 bytes = 20 B / 32 w).
typedef struct __attribute__((packed)) {
  uint8_t  qs[64];
  uint16_t d[4];   // binary16 deltas for rows 0..3
  uint16_t m[4];   // binary16 mins for rows 0..3
} rm10_q41_4row_t;

// 4-row interleaved packed Q6_K block (256 cols x 4 rows = 1024 weights, 840 B = 210 B/row).
// 4 groups of 64 cols (4 subblocks of 16 cols each):
//   ql[g][r*32 +  0..15]: low nibbles = sb(g*4+0)[0..15], high nibbles = sb(g*4+2)[0..15]
//   ql[g][r*32 + 16..31]: low nibbles = sb(g*4+1)[0..15], high nibbles = sb(g*4+3)[0..15]
//   qh[g][r*16 +  0..15]: bits 1:0 = sb(g*4+0), bits 3:2 = sb(g*4+1), bits 5:4 = sb(g*4+2), bits 7:6 = sb(g*4+3)
//   sc[s][r]: int8 scale for subblock s (0..15), row r (0..3)
//   d[r]:     binary16 superblock scale for row r (0..3)
typedef struct __attribute__((packed)) {
  uint8_t  ql[4][128];
  uint8_t  qh[4][64];
  int8_t   sc[16][4];
  uint16_t d[4];
} rm10_q6p_4row_t;

typedef struct __attribute__((packed)) {
  char     magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t dim;
  uint32_t hidden_dim;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t vocab_size;
  uint32_t eos_token;
  float    rms_eps;
  float    rope_theta;
  uint32_t reserved[4];
  uint32_t layer_down_type[RM10_MAX_LAYERS]; // RM10_TYPE_Q4_0_4ROW or RM10_TYPE_Q4_1_4ROW
  uint64_t off_layers[RM10_MAX_LAYERS];
  uint64_t off_out_norm;
  uint64_t off_tok_embd;
  uint64_t file_size;
} rm10_header_t;

static inline uint64_t rm10_align64(uint64_t x) { return (x + 63ULL) & ~63ULL; }
