// Hexagon HTP v79 prefill accelerator + shared zero-copy rpcmem buffer manager
// for rm10_ours (Snapdragon 8 Elite / SM8750).
#pragma once
#include <cstddef>
#include <cstdint>

#include "rm10_format.h"

namespace rm10_ours {

struct HtpLayerDescs {
  const float *attn_norm;
  const float *q_norm;
  const float *k_norm;
  const void  *w_q;
  const void  *w_k;
  const void  *w_v;
  const void  *w_o;
  const float *ffn_norm;
  const void  *w_gate;
  const void  *w_up;
  const void  *w_down;
  uint32_t     down_type; // RM10_TYPE_Q4_0_HTP or RM10_TYPE_Q4_1_HTP
};

struct HtpPrefillContext;

// Create & initialize Hexagon HTP v79 session (returns nullptr if unavailable or RM10_NO_HTP=1).
HtpPrefillContext *htp_prefill_create(const rm10_header_t &hdr, int max_ctx);
void               htp_prefill_destroy(HtpPrefillContext *ctx);

// Allocate the 2 shared rpcmem weight buffers (layers 0..split-1 and split..L-1)
// and the shared Q8_0 KV cache buffer (token-major [L][max_ctx][NKV] x 136 B, K then V).
// Returns CPU-coherent pointers directly usable by BOTH Hexagon HTP and Oryon CPU!
int htp_prefill_alloc_buffers(HtpPrefillContext *ctx,
                              size_t w0_bytes, size_t w1_bytes, int split_layer,
                              uint8_t **out_w0_base, uint8_t **out_w1_base,
                              void **out_k_cache, void **out_v_cache);

// Register all 36 layers' pre-tiled HTP weights (zero runtime repack!) & Q8_0 KV cache tensors.
int htp_prefill_bind_weights(HtpPrefillContext *ctx, const HtpLayerDescs *layers, int n_layers);

// Run 36-layer Qwen3 prefill on Hexagon HTP v79 for `n_tok` tokens starting at `start_pos`.
// - `x_in_f32`:  [n_tok * dim] token embeddings (CPU F32).
// - Writes Q8_0 K & V directly into shared rpcmem `k_cache` / `v_cache` at `[start_pos .. start_pos+n_tok-1]`.
// - `x_out_f32`: receives hidden states for tokens `[out_from .. n_tok-1]` ([(n_tok - out_from) * dim] F32).
//   Pass `out_from = n_tok - 1` for standard prefill (only last token needed for LM head),
//   or `out_from = logits_from` for eval_logits / KLD!
// - `tap_layers` / `aux_out_f32`: optional 3-layer EAGLE-3 auxiliary hidden state capture.
//   When non-null, writes `[n_tok][3][dim]` F32 (outputs of layers tap_layers[0..2]).
int htp_prefill_run(HtpPrefillContext *ctx,
                    const float *x_in_f32, int n_tok, int start_pos,
                    int out_from, float *x_out_f32,
                    const int tap_layers[3] = nullptr, float *aux_out_f32 = nullptr);

}  // namespace rm10_ours
