// Zero-dependency C++20 Qwen3 GPT-2 byte-level BPE tokenizer + O(1) UTF-8 detokenizer.
// Loads RM10TOK1 (~3.65 MB, extracted by tools/pack_tokenizer.py) in < 20 ms.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rm10_ours {

struct Qwen3Tokenizer {
  uint32_t n_vocab = 0;
  uint32_t n_merges = 0;
  uint32_t eos_id = 151645;
  uint32_t bos_id = 151643;
  uint32_t im_start_id = 151644;
  uint32_t im_end_id = 151645;

  std::vector<std::string> id_to_bytes;  // pre-decoded raw UTF-8 bytes for O(1) detokenization
  std::vector<uint8_t>     token_type;   // 3 == CONTROL (special token)
  std::vector<std::pair<std::string, int32_t>> specials;  // sorted longest-first for greedy match
  int32_t byte_to_id[256]{};
  // key = ((uint64_t)left << 32) | right -> {rank, merged_id}
  std::unordered_map<uint64_t, uint64_t> merge_map;

  static inline void build_gpt2_byte_tables(std::string byte_to_utf8[256],
                                            std::unordered_map<uint32_t, uint8_t> &cp_to_byte) {
    bool printable[256]{};
    for (int b = 33; b <= 126; b++) printable[b] = true;
    for (int b = 161; b <= 172; b++) printable[b] = true;
    for (int b = 174; b <= 255; b++) printable[b] = true;

    auto encode_utf8 = [](uint32_t cp) -> std::string {
      std::string s;
      if (cp < 0x80) {
        s.push_back((char)cp);
      } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
      } else {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
      }
      return s;
    };

    uint32_t extra = 256;
    for (int b = 0; b < 256; b++) {
      uint32_t cp = printable[b] ? (uint32_t)b : extra++;
      byte_to_utf8[b] = encode_utf8(cp);
      cp_to_byte[cp] = (uint8_t)b;
    }
  }

  static inline uint32_t next_utf8_cp(const std::string &s, size_t &i) {
    uint8_t c = (uint8_t)s[i++];
    if (c < 0x80) return c;
    if ((c & 0xE0) == 0xC0 && i < s.size()) {
      uint32_t cp = ((c & 0x1F) << 6) | ((uint8_t)s[i++] & 0x3F);
      return cp;
    }
    if ((c & 0xF0) == 0xE0 && i + 1 < s.size()) {
      uint32_t cp = ((c & 0x0F) << 12) | (((uint8_t)s[i] & 0x3F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
      i += 2;
      return cp;
    }
    if ((c & 0xF8) == 0xF0 && i + 2 < s.size()) {
      uint32_t cp = ((c & 0x07) << 18) | (((uint8_t)s[i] & 0x3F) << 12) |
                    (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F);
      i += 3;
      return cp;
    }
    return c;
  }

  static inline bool is_letter_cp(uint32_t cp) {
    if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (cp >= 0xC0 && cp <= 0x02AF && cp != 0xD7 && cp != 0xF7) return true;  // Latin ext
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;  // Greek/Cyrillic/Hebrew/Arabic/etc.
    if (cp >= 0x3040 && cp <= 0x9FFF) return true;  // CJK / Kana
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
    return false;
  }

  static inline bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
  }

  static inline bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
  }

  int load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    struct {
      char magic[8];
      uint32_t nv, nm, eos, bos, ims, ime;
    } h{};
    if (fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, "RM10TOK1", 8) != 0) {
      fclose(f);
      return -2;
    }
    n_vocab = h.nv;
    n_merges = h.nm;
    eos_id = h.eos;
    bos_id = h.bos;
    im_start_id = h.ims;
    im_end_id = h.ime;

    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;
    build_gpt2_byte_tables(byte_to_utf8, cp_to_byte);
    std::unordered_map<std::string, int> utf8_to_byte_idx;
    for (int b = 0; b < 256; b++) {
      utf8_to_byte_idx[byte_to_utf8[b]] = b;
      byte_to_id[b] = -1;
    }

    id_to_bytes.resize(n_vocab);
    token_type.resize(n_vocab);
    specials.clear();

    for (uint32_t id = 0; id < n_vocab; id++) {
      uint8_t tt = 0;
      uint16_t len = 0;
      if (fread(&tt, 1, 1, f) != 1 || fread(&len, 2, 1, f) != 1) { fclose(f); return -3; }
      std::string raw(len, '\0');
      if (len > 0 && fread(raw.data(), 1, len, f) != len) { fclose(f); return -4; }
      token_type[id] = tt;
      if (tt == 3 && len > 0) {
        id_to_bytes[id] = raw;
        specials.emplace_back(raw, (int32_t)id);
      } else {
        auto it = utf8_to_byte_idx.find(raw);
        if (it != utf8_to_byte_idx.end() && byte_to_id[it->second] < 0) {
          byte_to_id[it->second] = (int32_t)id;
        }
        // Decode GPT-2 unicode characters back to raw UTF-8 bytes
        std::string dec;
        dec.reserve(len);
        size_t i = 0;
        while (i < raw.size()) {
          uint32_t cp = next_utf8_cp(raw, i);
          auto bi = cp_to_byte.find(cp);
          if (bi != cp_to_byte.end()) dec.push_back((char)bi->second);
          else if (cp < 0x80) dec.push_back((char)cp);
        }
        id_to_bytes[id] = std::move(dec);
      }
    }
    std::sort(specials.begin(), specials.end(),
              [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });

    merge_map.clear();
    merge_map.reserve((size_t)n_merges * 13 / 10 + 16);
    std::vector<uint32_t> mraw((size_t)n_merges * 3);
    if (n_merges > 0 && fread(mraw.data(), sizeof(uint32_t), (size_t)n_merges * 3, f) != (size_t)n_merges * 3) {
      fclose(f);
      return -5;
    }
    fclose(f);
    for (uint32_t r = 0; r < n_merges; r++) {
      uint64_t key = ((uint64_t)mraw[(size_t)r * 3 + 0] << 32) | (uint64_t)mraw[(size_t)r * 3 + 1];
      uint64_t val = ((uint64_t)r << 32) | (uint64_t)mraw[(size_t)r * 3 + 2];
      merge_map.emplace(key, val);
    }
    return 0;
  }

  // Qwen2/Qwen3 pre-tokenizer split (exact match to llama.cpp qwen2 regex for ASCII + Unicode)
  static void pretokenize_qwen3(const std::string &text, std::vector<std::string> &chunks) {
    const size_t N = text.size();
    size_t i = 0;
    auto peek_cp = [&](size_t pos, size_t &next_pos) -> uint32_t {
      next_pos = pos;
      return next_utf8_cp(text, next_pos);
    };
    while (i < N) {
      // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
      if (text[i] == '\'' && i + 1 < N) {
        char c1 = (char)tolower((unsigned char)text[i + 1]);
        char c2 = (i + 2 < N) ? (char)tolower((unsigned char)text[i + 2]) : 0;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
          chunks.emplace_back(text, i, 2); i += 2; continue;
        }
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          chunks.emplace_back(text, i, 3); i += 3; continue;
        }
      }
      size_t j = i;
      uint32_t cp = peek_cp(i, j);

      // 2. [^\r\n\p{L}\p{N}]?\p{L}+
      if (is_letter_cp(cp)) {
        size_t e = j;
        while (e < N) {
          size_t ne = e;
          if (!is_letter_cp(peek_cp(e, ne))) break;
          e = ne;
        }
        chunks.emplace_back(text, i, e - i); i = e; continue;
      }
      if (cp != '\r' && cp != '\n' && !is_digit_cp(cp) && j < N) {
        size_t j2 = j;
        if (is_letter_cp(peek_cp(j, j2))) {
          size_t e = j2;
          while (e < N) {
            size_t ne = e;
            if (!is_letter_cp(peek_cp(e, ne))) break;
            e = ne;
          }
          chunks.emplace_back(text, i, e - i); i = e; continue;
        }
      }

      // 3. Single digit \p{N}
      if (is_digit_cp(cp)) {
        chunks.emplace_back(text, i, j - i); i = j; continue;
      }

      // 4. [ ]?[^\s\p{L}\p{N}]+[\r\n]*
      auto is_punct = [&](uint32_t c) { return !is_space_cp(c) && !is_letter_cp(c) && !is_digit_cp(c); };
      if (is_punct(cp) || (cp == ' ' && j < N && [&]() { size_t t = j; return is_punct(peek_cp(j, t)); }())) {
        size_t e = (cp == ' ') ? j : i;
        while (e < N) {
          size_t ne = e;
          if (!is_punct(peek_cp(e, ne))) break;
          e = ne;
        }
        while (e < N && (text[e] == '\r' || text[e] == '\n')) e++;
        chunks.emplace_back(text, i, e - i); i = e; continue;
      }

      // 5. \s*[\r\n]+ or \s+(?!\S) or \s+
      if (is_space_cp(cp)) {
        size_t e = i;
        size_t last_nl = std::string::npos;
        while (e < N) {
          size_t ne = e;
          uint32_t c = peek_cp(e, ne);
          if (!is_space_cp(c)) break;
          if (c == '\r' || c == '\n') last_nl = ne;
          e = ne;
        }
        if (last_nl != std::string::npos) {
          chunks.emplace_back(text, i, last_nl - i); i = last_nl; continue;
        }
        if (e < N && e > i + 1) {
          // \s+(?!\S): leave the final single space to attach to the next token!
          chunks.emplace_back(text, i, e - i - 1); i = e - 1; continue;
        }
        chunks.emplace_back(text, i, e - i); i = e; continue;
      }

      chunks.emplace_back(text, i, j - i); i = j;
    }
  }

  void bpe_encode_chunk(const std::string &chunk, std::vector<int32_t> &out) const {
    if (chunk.empty()) return;
    std::vector<int32_t> ids;
    ids.reserve(chunk.size());
    for (unsigned char b : chunk) {
      if (byte_to_id[b] >= 0) ids.push_back(byte_to_id[b]);
    }
    while (ids.size() >= 2) {
      uint32_t best_rank = UINT32_MAX;
      uint32_t best_merged = 0;
      size_t best_pos = 0;
      for (size_t i = 0; i + 1 < ids.size(); i++) {
        uint64_t key = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
        auto it = merge_map.find(key);
        if (it != merge_map.end()) {
          uint32_t rank = (uint32_t)(it->second >> 32);
          if (rank < best_rank) {
            best_rank = rank;
            best_merged = (uint32_t)(it->second & 0xFFFFFFFFu);
            best_pos = i;
          }
        }
      }
      if (best_rank == UINT32_MAX) break;
      ids[best_pos] = (int32_t)best_merged;
      ids.erase(ids.begin() + (ptrdiff_t)best_pos + 1);
    }
    out.insert(out.end(), ids.begin(), ids.end());
  }

  std::vector<int32_t> encode(const std::string &text, bool parse_special = true) const {
    std::vector<int32_t> out;
    if (!parse_special) {
      std::vector<std::string> chunks;
      pretokenize_qwen3(text, chunks);
      for (const auto &c : chunks) bpe_encode_chunk(c, out);
      return out;
    }
    size_t pos = 0;
    const size_t N = text.size();
    while (pos < N) {
      // Find earliest special token match
      size_t best_pos = std::string::npos;
      size_t best_len = 0;
      int32_t best_id = -1;
      for (const auto &sp : specials) {
        size_t f = text.find(sp.first, pos);
        if (f != std::string::npos && (f < best_pos || (f == best_pos && sp.first.size() > best_len))) {
          best_pos = f;
          best_len = sp.first.size();
          best_id = sp.second;
        }
      }
      size_t seg_end = (best_pos == std::string::npos) ? N : best_pos;
      if (seg_end > pos) {
        std::vector<std::string> chunks;
        pretokenize_qwen3(text.substr(pos, seg_end - pos), chunks);
        for (const auto &c : chunks) bpe_encode_chunk(c, out);
      }
      if (best_id >= 0) {
        out.push_back(best_id);
        pos = best_pos + best_len;
      } else {
        break;
      }
    }
    return out;
  }

  const std::string &decode_token(int32_t id) const {
    static const std::string empty;
    if (id < 0 || (uint32_t)id >= n_vocab) return empty;
    return id_to_bytes[id];
  }

  std::string decode_all(const std::vector<int32_t> &ids) const {
    std::string s;
    for (int32_t id : ids) s += decode_token(id);
    return s;
  }
};

}  // namespace rm10_ours
