// JNI bridge for dev.rm10.inference.NativeEngine
// Wraps librm10_ours (Hybrid Hexagon HTP v79 + 6-perf-core CPU + EAGLE-3 / N-gram speculative decode)
// and Qwen3Tokenizer (RM10TOK1) for the RedMagic 10 Pro Android app.
#include <android/log.h>
#include <jni.h>

#include "rm10.h"
#include "rm10_engine.h"
#include "rm10_tokenizer.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "RM10_JNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "RM10_JNI", __VA_ARGS__)

namespace {

std::mutex g_mu;
rm10_engine_t *g_eng = nullptr;
rm10_ours::Qwen3Tokenizer g_tok;
bool g_tok_loaded = false;
std::string g_loaded_model;
std::string g_loaded_eagle3;
bool g_use_htp = true;
int32_t g_last_unfed_tok = -1;
std::atomic<bool> g_stop{false};

std::string jstr_to_std(JNIEnv *env, jstring s) {
  if (!s) return {};
  const char *p = env->GetStringUTFChars(s, nullptr);
  if (!p) return {};
  std::string out(p);
  env->ReleaseStringUTFChars(s, p);
  return out;
}

jbyteArray bytes_to_jbytearray(JNIEnv *env, const std::string &s) {
  jbyteArray arr = env->NewByteArray((jsize)s.size());
  if (!arr) return nullptr;
  if (!s.empty()) {
    env->SetByteArrayRegion(arr, 0, (jsize)s.size(), reinterpret_cast<const jbyte *>(s.data()));
  }
  return arr;
}

// Escape JSON string safely (ASCII + UTF-8 pass-through)
std::string json_esc(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out.push_back((char)c);
    }
  }
  return out;
}

// Return length of the longest valid complete UTF-8 prefix of `buf`.
size_t utf8_complete_prefix(const std::string &buf) {
  size_t i = 0;
  const size_t n = buf.size();
  while (i < n) {
    unsigned char c = (unsigned char)buf[i];
    size_t need = 1;
    if (c < 0x80) need = 1;
    else if ((c & 0xE0) == 0xC0) need = 2;
    else if ((c & 0xF0) == 0xE0) need = 3;
    else if ((c & 0xF8) == 0xF0) need = 4;
    else {
      // Stray invalid byte: advance 1 so we don't stall forever
      i += 1;
      continue;
    }
    if (i + need > n) break;  // incomplete trailing sequence
    i += need;
  }
  return i;
}

int32_t argmax_logits(const rm10_engine_t *e) {
  const float *lg = rm10_engine_logits(e);
  const int V = rm10_engine_vocab_size(e);
  int32_t best_i = 0;
  float best_v = lg[0];
  for (int i = 1; i < V; i++) {
    if (lg[i] > best_v) {
      best_v = lg[i];
      best_i = i;
    }
  }
  return best_i;
}

long read_memavailable_kb() {
  FILE *f = fopen("/proc/meminfo", "r");
  if (!f) return -1;
  char line[128];
  long kb = -1;
  while (fgets(line, sizeof(line), f)) {
    if (!strncmp(line, "MemAvailable:", 13)) {
      kb = atol(line + 13);
      break;
    }
  }
  fclose(f);
  return kb;
}

// Built-in benchmark prompts matching native/bench/prompts/p_{code,math,prose}.raw
static const char *kBenchCode =
    "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
    "<|im_start|>user\nWrite a clean Python implementation of an LRU cache using a doubly "
    "linked list and dictionary with O(1) get and put operations, including type hints "
    "and brief docstrings.<|im_end|>\n<|im_start|>assistant\n";

static const char *kBenchMath =
    "<|im_start|>system\nYou are a concise math tutor.<|im_end|>\n"
    "<|im_start|>user\nA train leaves Station A at 9:00 AM traveling at 80 km/h. Another "
    "train leaves Station B, 420 km away, at 9:30 AM traveling toward Station A at "
    "100 km/h. At what exact time and how far from Station A do the two trains meet? "
    "Show step-by-step calculations.<|im_end|>\n<|im_start|>assistant\n";

static const char *kBenchProse =
    "<|im_start|>system\nYou are a systems architect.<|im_end|>\n"
    "<|im_start|>user\nExplain how memory bandwidth limits autoregressive LLM token "
    "generation on mobile SoCs and why speculative decoding can break through the "
    "single-token bandwidth ceiling without changing the output distribution.<|im_end|>\n"
    "<|im_start|>assistant\n";

static const char *kQuickPrefillSeed =
    "The Snapdragon 8 Elite (SM8750) mobile platform features an octa-core Qualcomm Oryon CPU "
    "composed of two Prime cores clocked up to 4.32 GHz and six Performance cores clocked up "
    "to 3.53 GHz, paired with a Hexagon NPU (v79 architecture) and LPDDR5X-9600 memory "
    "delivering roughly 76.8 GB/s theoretical peak bandwidth. In autoregressive large language "
    "model inference, prefill is compute-bound because many prompt tokens are processed in "
    "parallel through large matrix multiplications, whereas single-token decode is strictly "
    "memory-bandwidth bound because each generated token must stream all model weights once "
    "from DRAM. By offloading prefill to the Hexagon HTP v79 tensor accelerator with shared "
    "zero-copy Q8_0 KV cache buffers and running decode on the six homogeneous performance "
    "cores using ARMv8.6 i8mm and dot-product instructions combined with lossless EAGLE-3 "
    "speculative decoding, a 4-billion parameter Qwen3 model achieves both over two thousand "
    "tokens per second prefill and over thirty-five tokens per second generation on device. ";

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_dev_rm10_inference_NativeEngine_nativeInit(
    JNIEnv *env, jobject /*thiz*/, jstring jNativeLibDir, jstring jTokenizerPath) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::string libDir = jstr_to_std(env, jNativeLibDir);
  std::string tokPath = jstr_to_std(env, jTokenizerPath);

  if (!libDir.empty()) {
    setenv("ADSP_LIBRARY_PATH", libDir.c_str(), 1);
    setenv("GGML_HEXAGON_VERBOSE", "0", 1);
    LOGI("Set ADSP_LIBRARY_PATH=%s", libDir.c_str());
  }

  bool tok_ok = false;
  std::string err;
  if (!tokPath.empty()) {
    double t0 = rm10_now();
    int rc = g_tok.load(tokPath.c_str());
    double dt = (rm10_now() - t0) * 1e3;
    if (rc == 0) {
      g_tok_loaded = true;
      tok_ok = true;
      LOGI("Loaded tokenizer (%u vocab, %u merges) in %.1f ms", g_tok.n_vocab, g_tok.n_merges, dt);
    } else {
      g_tok_loaded = false;
      err = "Tokenizer load failed (rc=" + std::to_string(rc) + ")";
      LOGE("%s: %s", err.c_str(), tokPath.c_str());
    }
  } else {
    err = "Empty tokenizer path";
  }

  char buf[512];
  snprintf(buf, sizeof(buf),
           "{\"ok\":%s,\"vocab\":%u,\"merges\":%u,\"error\":\"%s\"}",
           tok_ok ? "true" : "false", g_tok.n_vocab, g_tok.n_merges, json_esc(err).c_str());
  return env->NewStringUTF(buf);
}

JNIEXPORT jstring JNICALL
Java_dev_rm10_inference_NativeEngine_nativeLoadModel(
    JNIEnv *env, jobject /*thiz*/, jstring jModelPath, jstring jEagle3Path,
    jboolean useHtp, jboolean useEagle3, jboolean useNgram, jint maxCtx) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::string modelPath = jstr_to_std(env, jModelPath);
  std::string eagle3Path = jstr_to_std(env, jEagle3Path);

  if (g_eng) {
    rm10_engine_destroy(g_eng);
    g_eng = nullptr;
  }
  g_last_unfed_tok = -1;

  setenv("RM10_NO_HTP", useHtp ? "0" : "1", 1);
  // Clear env speculative overrides so our explicit C API controls everything cleanly
  unsetenv("RM10_EAGLE3");
  unsetenv("RM10_SPEC");
  g_use_htp = (useHtp != JNI_FALSE);

  rm10_engine_config_t cfg{};
  cfg.max_ctx = (maxCtx >= 512 && maxCtx <= 16384) ? (int)maxCtx : 4096;
  cfg.decode_threads = 6;
  cfg.prefill_threads = 8;
  cfg.madvise_mode = 0;

  double t0 = rm10_now();
  g_eng = rm10_engine_create(&cfg);
  if (!g_eng) {
    return env->NewStringUTF("{\"ok\":false,\"error\":\"rm10_engine_create failed\"}");
  }
  int rc = rm10_engine_load(g_eng, modelPath.c_str());
  if (rc != 0) {
    rm10_engine_destroy(g_eng);
    g_eng = nullptr;
    char ebuf[256];
    snprintf(ebuf, sizeof(ebuf), "{\"ok\":false,\"error\":\"rm10_engine_load failed (rc=%d)\"}", rc);
    LOGE("rm10_engine_load(%s) failed rc=%d", modelPath.c_str(), rc);
    return env->NewStringUTF(ebuf);
  }

  bool e3_loaded = false;
  if (!eagle3Path.empty()) {
    int erc = rm10_engine_load_eagle3(g_eng, eagle3Path.c_str());
    if (erc == 0) {
      e3_loaded = true;
      g_loaded_eagle3 = eagle3Path;
      LOGI("Loaded EAGLE-3 drafter: %s", eagle3Path.c_str());
    } else {
      g_loaded_eagle3.clear();
      LOGE("EAGLE-3 drafter load failed (rc=%d): %s", erc, eagle3Path.c_str());
    }
  } else {
    g_loaded_eagle3.clear();
  }

  rm10_engine_set_spec(g_eng, (useEagle3 && e3_loaded) ? 1 : 0, useNgram ? 1 : 0, 1, 5);
  double t_load = rm10_now() - t0;
  g_loaded_model = modelPath;

  rm10_engine_stats_t est{};
  rm10_engine_get_stats(g_eng, &est);
  long free_kb = read_memavailable_kb();

  LOGI("Model loaded in %.3fs | backend=%s | pss=%ldMB | free=%ldMB | e3=%d",
       t_load, est.backend ? est.backend : "?", est.pss_kb / 1024, free_kb / 1024, (int)e3_loaded);

  char buf[512];
  snprintf(buf, sizeof(buf),
           "{\"ok\":true,\"load_s\":%.3f,\"backend\":\"%s\",\"pss_mb\":%ld,\"rss_mb\":%ld,"
           "\"free_ram_mb\":%ld,\"max_ctx\":%d,\"eagle3_loaded\":%s,\"htp_active\":%s}",
           t_load, est.backend ? est.backend : "unknown",
           est.pss_kb / 1024, est.rss_kb / 1024, free_kb / 1024,
           est.max_ctx, e3_loaded ? "true" : "false",
           (est.backend && strstr(est.backend, "htp") != nullptr) ? "true" : "false");
  return env->NewStringUTF(buf);
}

JNIEXPORT void JNICALL
Java_dev_rm10_inference_NativeEngine_nativeUnload(JNIEnv * /*env*/, jobject /*thiz*/) {
  g_stop.store(true, std::memory_order_release);
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_eng) {
    rm10_engine_destroy(g_eng);
    g_eng = nullptr;
  }
  g_loaded_model.clear();
  g_loaded_eagle3.clear();
  g_last_unfed_tok = -1;
}

JNIEXPORT void JNICALL
Java_dev_rm10_inference_NativeEngine_nativeReset(JNIEnv * /*env*/, jobject /*thiz*/) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_eng) {
    rm10_engine_reset(g_eng);
    rm10_engine_reset_spec_stats(g_eng);
  }
  g_last_unfed_tok = -1;
}

JNIEXPORT void JNICALL
Java_dev_rm10_inference_NativeEngine_nativeStop(JNIEnv * /*env*/, jobject /*thiz*/) {
  g_stop.store(true, std::memory_order_release);
}

JNIEXPORT jboolean JNICALL
Java_dev_rm10_inference_NativeEngine_nativeSetSpec(
    JNIEnv * /*env*/, jobject /*thiz*/,
    jboolean enableEagle3, jboolean enableNgram, jint specMode, jint specK) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_eng) return JNI_FALSE;
  rm10_engine_set_spec(g_eng, enableEagle3 ? 1 : 0, enableNgram ? 1 : 0, (int)specMode, (int)specK);
  // Reset KV cleanly so EAGLE-3 aux hidden state cache stays in sync if toggled
  rm10_engine_reset(g_eng);
  rm10_engine_reset_spec_stats(g_eng);
  g_last_unfed_tok = -1;
  return JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_dev_rm10_inference_NativeEngine_nativeGetStatus(JNIEnv *env, jobject /*thiz*/) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_eng) {
    char buf[256];
    snprintf(buf, sizeof(buf), "{\"loaded\":false,\"tok_loaded\":%s,\"free_ram_mb\":%ld}",
             g_tok_loaded ? "true" : "false", read_memavailable_kb() / 1024);
    return env->NewStringUTF(buf);
  }
  rm10_engine_stats_t est{};
  rm10_spec_stats_t sst{};
  rm10_engine_get_stats(g_eng, &est);
  rm10_engine_get_spec_stats(g_eng, &sst);
  char buf[640];
  snprintf(buf, sizeof(buf),
           "{\"loaded\":true,\"tok_loaded\":%s,\"backend\":\"%s\",\"htp_active\":%s,"
           "\"pss_mb\":%ld,\"rss_mb\":%ld,\"free_ram_mb\":%ld,"
           "\"ctx_used\":%d,\"max_ctx\":%d,"
           "\"eagle3_loaded\":%s,\"eagle3_enabled\":%s,\"ngram_enabled\":%s,"
           "\"spec_mode\":%d,\"spec_k\":%d}",
           g_tok_loaded ? "true" : "false",
           est.backend ? est.backend : "unknown",
           (est.backend && strstr(est.backend, "htp") != nullptr) ? "true" : "false",
           est.pss_kb / 1024, est.rss_kb / 1024, read_memavailable_kb() / 1024,
           est.ctx_used, est.max_ctx,
           sst.eagle3_loaded ? "true" : "false",
           sst.eagle3_enabled ? "true" : "false",
           sst.ngram_enabled ? "true" : "false",
           sst.spec_mode, sst.spec_k);
  return env->NewStringUTF(buf);
}

JNIEXPORT jstring JNICALL
Java_dev_rm10_inference_NativeEngine_nativeChatTurn(
    JNIEnv *env, jobject /*thiz*/,
    jstring jUserPrompt, jstring jSystemPrompt,
    jint maxNewTokens, jboolean isFirstTurn, jobject callback) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_eng || !g_tok_loaded) {
    return env->NewStringUTF("{\"ok\":false,\"error\":\"Engine or tokenizer not loaded\"}");
  }
  g_stop.store(false, std::memory_order_release);

  std::string userPrompt = jstr_to_std(env, jUserPrompt);
  std::string sysPrompt = jstr_to_std(env, jSystemPrompt);

  jclass cbCls = callback ? env->GetObjectClass(callback) : nullptr;
  jmethodID onTokenMid = cbCls
      ? env->GetMethodID(cbCls, "onToken", "([BIDDDIDD)V")
      : nullptr;

  rm10_engine_stats_t est_before{};
  rm10_engine_get_stats(g_eng, &est_before);

  std::vector<int32_t> prompt_ids;
  if (isFirstTurn || est_before.ctx_used == 0) {
    rm10_engine_reset(g_eng);
    g_last_unfed_tok = -1;
    std::string full;
    if (!sysPrompt.empty()) {
      full += "<|im_start|>system\n" + sysPrompt + "<|im_end|>\n";
    }
    full += "<|im_start|>user\n" + userPrompt + "<|im_end|>\n<|im_start|>assistant\n";
    prompt_ids = g_tok.encode(full, true);
  } else {
    // Continue multi-turn KV cache cleanly!
    if (g_last_unfed_tok >= 0 && g_last_unfed_tok != (int32_t)g_tok.im_end_id &&
        g_last_unfed_tok != (int32_t)g_tok.eos_id) {
      prompt_ids.push_back(g_last_unfed_tok);
    }
    std::string cont = "<|im_end|>\n<|im_start|>user\n" + userPrompt +
                       "<|im_end|>\n<|im_start|>assistant\n";
    auto more = g_tok.encode(cont, true);
    prompt_ids.insert(prompt_ids.end(), more.begin(), more.end());
  }

  rm10_engine_stats_t est{};
  rm10_engine_get_stats(g_eng, &est);
  if (est.ctx_used + (int)prompt_ids.size() + 4 >= est.max_ctx) {
    return env->NewStringUTF("{\"ok\":false,\"error\":\"Context limit reached. Tap New Chat to reset.\"}");
  }

  rm10_engine_reset_spec_stats(g_eng);

  double t_turn0 = rm10_now();
  rm10_step_stats_t pf_st{};
  int prc = rm10_engine_prefill(g_eng, prompt_ids.data(), (int)prompt_ids.size(), &pf_st);
  if (prc != 0) {
    char ebuf[192];
    snprintf(ebuf, sizeof(ebuf), "{\"ok\":false,\"error\":\"Prefill failed (rc=%d)\"}", prc);
    return env->NewStringUTF(ebuf);
  }
  double ttft_ms = (rm10_now() - t_turn0) * 1e3;
  double pp_tps = (pf_st.elapsed_s > 0.0) ? ((double)prompt_ids.size() / pf_st.elapsed_s) : 0.0;

  int32_t tok = argmax_logits(g_eng);
  double t_dec0 = rm10_now();
  int gen_count = 0;
  int cur_ctx = est.ctx_used + (int)prompt_ids.size();
  const int max_ctx = est.max_ctx;
  std::string utf8_buf;
  bool hit_eos = false;
  int limit = (maxNewTokens > 0) ? (int)maxNewTokens : 512;

  auto flush_chunk = [&](bool force_all, double cur_tps, int ctx_now, double tpc, double acc) {
    if (!onTokenMid || utf8_buf.empty()) return;
    size_t valid_len = force_all ? utf8_buf.size() : utf8_complete_prefix(utf8_buf);
    if (valid_len == 0) return;
    std::string chunk = utf8_buf.substr(0, valid_len);
    utf8_buf.erase(0, valid_len);
    jbyteArray arr = bytes_to_jbytearray(env, chunk);
    if (arr) {
      env->CallVoidMethod(callback, onTokenMid, arr, (jint)gen_count,
                          (jdouble)cur_tps, (jdouble)ttft_ms, (jdouble)(cur_tps * 2.37),
                          (jint)ctx_now, (jdouble)tpc, (jdouble)acc);
      env->DeleteLocalRef(arr);
    }
  };

  while (gen_count < limit && !g_stop.load(std::memory_order_acquire)) {
    if (tok == (int32_t)g_tok.im_end_id || tok == (int32_t)g_tok.eos_id || tok == 151643) {
      hit_eos = true;
      g_last_unfed_tok = tok;
      break;
    }

    gen_count++;
    const std::string &piece = g_tok.decode_token(tok);
    utf8_buf += piece;

    double elapsed_dec = rm10_now() - t_dec0;
    double cur_tps = (gen_count > 1 && elapsed_dec > 1e-4) ? ((gen_count - 1) / elapsed_dec) : 0.0;
    rm10_spec_stats_t sst{};
    rm10_engine_get_spec_stats(g_eng, &sst);
    double tpc = (sst.cycles > 0) ? ((double)sst.emitted / (double)sst.cycles) : 1.0;
    double acc = (sst.drafted > 0) ? (100.0 * sst.accepted / sst.drafted) : 0.0;

    flush_chunk(false, cur_tps, cur_ctx + 1, tpc, acc);

    if (cur_ctx + 2 >= max_ctx || gen_count >= limit ||
        g_stop.load(std::memory_order_acquire)) {
      g_last_unfed_tok = tok;
      break;
    }

    int32_t next_tok = 0;
    int drc = rm10_engine_decode_step(g_eng, tok, &next_tok, nullptr);
    if (drc != 0) {
      g_last_unfed_tok = -1;
      break;
    }
    cur_ctx++;
    tok = next_tok;
  }

  double dec_s = rm10_now() - t_dec0;
  double final_tps = (gen_count > 1 && dec_s > 1e-4) ? ((gen_count - 1) / dec_s) : 0.0;
  rm10_engine_get_stats(g_eng, &est);
  rm10_spec_stats_t sst{};
  rm10_engine_get_spec_stats(g_eng, &sst);
  double tpc = (sst.cycles > 0) ? ((double)sst.emitted / (double)sst.cycles) : 1.0;
  double acc = (sst.drafted > 0) ? (100.0 * sst.accepted / sst.drafted) : 0.0;
  flush_chunk(true, final_tps, est.ctx_used, tpc, acc);

  if (cbCls) env->DeleteLocalRef(cbCls);

  char out[768];
  snprintf(out, sizeof(out),
           "{\"ok\":true,\"prompt_tokens\":%zu,\"gen_tokens\":%d,\"ttft_ms\":%.1f,"
           "\"pp_tps\":%.1f,\"tg_tps\":%.2f,\"eff_gbs\":%.1f,"
           "\"ctx_used\":%d,\"max_ctx\":%d,\"tok_per_cycle\":%.2f,\"acc_pct\":%.1f,"
           "\"spec_cycles\":%d,\"stopped\":%s,\"hit_eos\":%s,\"backend\":\"%s\"}",
           prompt_ids.size(), gen_count, ttft_ms,
           pp_tps, final_tps, final_tps * 2.37,
           est.ctx_used, est.max_ctx, tpc, acc, sst.cycles,
           g_stop.load() ? "true" : "false",
           hit_eos ? "true" : "false",
           est.backend ? est.backend : "unknown");
  return env->NewStringUTF(out);
}

JNIEXPORT jstring JNICALL
Java_dev_rm10_inference_NativeEngine_nativeRunBench(
    JNIEnv *env, jobject /*thiz*/, jstring jSuiteName, jobject callback) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_eng || !g_tok_loaded) {
    return env->NewStringUTF("{\"ok\":false,\"error\":\"Engine or tokenizer not loaded\"}");
  }
  g_stop.store(false, std::memory_order_release);
  std::string suite = jstr_to_std(env, jSuiteName);

  jclass cbCls = callback ? env->GetObjectClass(callback) : nullptr;
  jmethodID onProgMid = cbCls
      ? env->GetMethodID(cbCls, "onProgress", "(Ljava/lang/String;ILjava/lang/String;)V")
      : nullptr;

  auto report = [&](const std::string &stage, int pct, const std::string &detail) {
    if (!onProgMid) return;
    jstring js = env->NewStringUTF(stage.c_str());
    jstring jd = env->NewStringUTF(detail.c_str());
    env->CallVoidMethod(callback, onProgMid, js, (jint)pct, jd);
    env->DeleteLocalRef(js);
    env->DeleteLocalRef(jd);
  };

  // Save current spec config to restore after benchmark
  rm10_spec_stats_t orig_spec{};
  rm10_engine_get_spec_stats(g_eng, &orig_spec);
  rm10_engine_stats_t est{};
  rm10_engine_get_stats(g_eng, &est);

  std::ostringstream json;
  json << "{\"ok\":true,\"suite\":\"" << json_esc(suite) << "\",\"backend\":\""
       << (est.backend ? est.backend : "unknown") << "\",\"results\":[";

  bool first_item = true;
  auto push_item = [&](const std::string &item_json) {
    if (!first_item) json << ",";
    first_item = false;
    json << item_json;
  };

  auto run_gen = [&](const std::vector<int32_t> &toks, int n_gen,
                     double &pp_tps, double &ttft_ms, double &tg_tps,
                     double &tpc, double &acc_pct) -> bool {
    rm10_engine_reset(g_eng);
    rm10_engine_reset_spec_stats(g_eng);
    double t0 = rm10_now();
    rm10_step_stats_t pst{};
    if (rm10_engine_prefill(g_eng, toks.data(), (int)toks.size(), &pst) != 0) return false;
    ttft_ms = (rm10_now() - t0) * 1e3;
    pp_tps = (pst.elapsed_s > 0.0) ? ((double)toks.size() / pst.elapsed_s) : 0.0;
    int32_t tok = argmax_logits(g_eng);
    double td0 = rm10_now();
    int steps = n_gen - 1;
    int done = 0;
    for (int k = 0; k < steps; k++) {
      if (g_stop.load(std::memory_order_acquire)) break;
      int32_t nxt = 0;
      if (rm10_engine_decode_step(g_eng, tok, &nxt, nullptr) != 0) break;
      tok = nxt;
      done++;
    }
    double dt = rm10_now() - td0;
    tg_tps = (done > 0 && dt > 1e-4) ? ((double)done / dt) : 0.0;
    rm10_spec_stats_t sst{};
    rm10_engine_get_spec_stats(g_eng, &sst);
    tpc = (sst.cycles > 0) ? ((double)sst.emitted / (double)sst.cycles) : 1.0;
    acc_pct = (sst.drafted > 0) ? (100.0 * sst.accepted / sst.drafted) : 0.0;
    return true;
  };

  if (suite == "quick") {
    // Build a 512-token prompt from kQuickPrefillSeed
    std::string big;
    for (int i = 0; i < 6; i++) big += kQuickPrefillSeed;
    auto toks = g_tok.encode(big, false);
    if (toks.size() > 512) toks.resize(512);

    report("Warmup", 10, "Priming Hexagon HTP + CPU caches...");
    double pp = 0, ttft = 0, tg = 0, tpc = 1, acc = 0;
    run_gen(toks, 16, pp, ttft, tg, tpc, acc);

    // 1. Baseline (no spec) pp512 + tg128
    report("Baseline pp512 + tg128", 40, "Measuring raw NPU prefill + 6-core CPU decode...");
    rm10_engine_set_spec(g_eng, 0, 0, orig_spec.spec_mode, orig_spec.spec_k);
    run_gen(toks, 128, pp, ttft, tg, tpc, acc);
    {
      char b[384];
      snprintf(b, sizeof(b),
               "{\"name\":\"pp512 + tg128 (Base)\",\"pp_tps\":%.1f,\"tg_tps\":%.2f,"
               "\"eff_gbs\":%.1f,\"ttft_ms\":%.1f,\"tok_per_cycle\":1.00,\"acc_pct\":0.0}",
               pp, tg, tg * 2.37, ttft);
      push_item(b);
    }

    // 2. EAGLE-3 on coding prompt (tg128) if loaded
    if (orig_spec.eagle3_loaded && !g_stop.load()) {
      report("EAGLE-3 Code tg128", 75, "Measuring speculative decode on Python coding...");
      rm10_engine_set_spec(g_eng, 1, 0, 1, 5);
      auto ctoks = g_tok.encode(kBenchCode, true);
      run_gen(ctoks, 128, pp, ttft, tg, tpc, acc);
      char b[384];
      snprintf(b, sizeof(b),
               "{\"name\":\"Code tg128 (EAGLE-3)\",\"pp_tps\":%.1f,\"tg_tps\":%.2f,"
               "\"eff_gbs\":%.1f,\"ttft_ms\":%.1f,\"tok_per_cycle\":%.2f,\"acc_pct\":%.1f}",
               pp, tg, tg * 2.37, ttft, tpc, acc);
      push_item(b);
    }
    report("Complete", 100, "Quick benchmark finished.");
  } else if (suite == "spec") {
    const char *names[3] = {"Python Code", "Math Reasoning", "Tech Prose"};
    const char *prompts[3] = {kBenchCode, kBenchMath, kBenchProse};
    for (int i = 0; i < 3 && !g_stop.load(); i++) {
      auto toks = g_tok.encode(prompts[i], true);
      double pp_b = 0, ttft_b = 0, tg_b = 0, tpc_b = 1, acc_b = 0;
      double pp_e = 0, ttft_e = 0, tg_e = 0, tpc_e = 1, acc_e = 0;

      report(std::string(names[i]) + " (Baseline)", 10 + i * 30, "Running baseline 192 tokens...");
      rm10_engine_set_spec(g_eng, 0, 0, 1, 5);
      run_gen(toks, 192, pp_b, ttft_b, tg_b, tpc_b, acc_b);

      if (orig_spec.eagle3_loaded && !g_stop.load()) {
        report(std::string(names[i]) + " (EAGLE-3)", 25 + i * 30, "Running EAGLE-3 adaptive 192 tokens...");
        rm10_engine_set_spec(g_eng, 1, 0, 1, 5);
        run_gen(toks, 192, pp_e, ttft_e, tg_e, tpc_e, acc_e);
      }

      double speedup = (tg_b > 0 && tg_e > 0) ? (tg_e / tg_b) : 1.0;
      char b[512];
      snprintf(b, sizeof(b),
               "{\"name\":\"%s\",\"base_tps\":%.2f,\"tg_tps\":%.2f,\"speedup\":%.2f,"
               "\"eff_gbs\":%.1f,\"pp_tps\":%.1f,\"ttft_ms\":%.1f,"
               "\"tok_per_cycle\":%.2f,\"acc_pct\":%.1f}",
               names[i], tg_b, (tg_e > 0 ? tg_e : tg_b), speedup,
               (tg_e > 0 ? tg_e : tg_b) * 2.37, pp_e > 0 ? pp_e : pp_b,
               ttft_e > 0 ? ttft_e : ttft_b, tpc_e, acc_e);
      push_item(b);
    }
    report("Complete", 100, "Speculative suite finished.");
  } else if (suite == "multiturn") {
    // 5-turn growing context (512 + 4x256 prefill, 128 gen per turn)
    rm10_engine_reset(g_eng);
    rm10_engine_reset_spec_stats(g_eng);
    std::string big;
    for (int i = 0; i < 8; i++) big += kQuickPrefillSeed;
    auto all_toks = g_tok.encode(big, false);
    int cursor = 0;
    for (int turn = 1; turn <= 5 && !g_stop.load(); turn++) {
      int pf_n = (turn == 1) ? 512 : 256;
      std::vector<int32_t> chunk(pf_n);
      for (int j = 0; j < pf_n; j++) chunk[j] = all_toks[(cursor + j) % all_toks.size()];
      cursor += pf_n;

      report("Turn " + std::to_string(turn) + " / 5", (turn - 1) * 20 + 10,
             "Prefill " + std::to_string(pf_n) + " + Decode 128...");

      rm10_engine_reset_spec_stats(g_eng);
      double t0 = rm10_now();
      rm10_step_stats_t pst{};
      rm10_engine_prefill(g_eng, chunk.data(), pf_n, &pst);
      double ttft_ms = (rm10_now() - t0) * 1e3;
      double pp_tps = pst.elapsed_s > 0 ? pf_n / pst.elapsed_s : 0.0;
      int32_t tok = argmax_logits(g_eng);

      double td0 = rm10_now();
      int done = 0;
      for (int k = 0; k < 127 && !g_stop.load(); k++) {
        int32_t nxt = 0;
        if (rm10_engine_decode_step(g_eng, tok, &nxt, nullptr) != 0) break;
        tok = nxt;
        done++;
      }
      double dt = rm10_now() - td0;
      double tg_tps = (done > 0 && dt > 1e-4) ? done / dt : 0.0;
      rm10_engine_get_stats(g_eng, &est);
      rm10_spec_stats_t sst{};
      rm10_engine_get_spec_stats(g_eng, &sst);
      double tpc = sst.cycles > 0 ? (double)sst.emitted / sst.cycles : 1.0;
      double acc = sst.drafted > 0 ? 100.0 * sst.accepted / sst.drafted : 0.0;

      char b[384];
      snprintf(b, sizeof(b),
               "{\"name\":\"Turn %d (ctx %d)\",\"pp_tps\":%.1f,\"tg_tps\":%.2f,"
               "\"eff_gbs\":%.1f,\"ttft_ms\":%.1f,\"tok_per_cycle\":%.2f,\"acc_pct\":%.1f}",
               turn, est.ctx_used, pp_tps, tg_tps, tg_tps * 2.37, ttft_ms, tpc, acc);
      push_item(b);
    }
    report("Complete", 100, "Multi-turn benchmark finished.");
  }

  // Restore original speculative config & reset KV cleanly
  rm10_engine_set_spec(g_eng, orig_spec.eagle3_enabled, orig_spec.ngram_enabled,
                       orig_spec.spec_mode, orig_spec.spec_k);
  rm10_engine_reset(g_eng);
  rm10_engine_reset_spec_stats(g_eng);
  g_last_unfed_tok = -1;

  rm10_engine_get_stats(g_eng, &est);
  json << "],\"pss_mb\":" << (est.pss_kb / 1024)
       << ",\"free_ram_mb\":" << (read_memavailable_kb() / 1024)
       << ",\"stopped\":" << (g_stop.load() ? "true" : "false") << "}";

  if (cbCls) env->DeleteLocalRef(cbCls);
  return env->NewStringUTF(json.str().c_str());
}

}  // extern "C"
