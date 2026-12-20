#!/usr/bin/env python3
"""Extract Qwen3 GPT-2 byte-level BPE tokenizer from a GGUF into compact RM10TOK1 format.

Format:
  Header (32 B): magic="RM10TOK1", n_vocab, n_merges, eos_id, bos_id, im_start_id, im_end_id (u32)
  Vocab table:   n_vocab entries of [u8 token_type, u16 byte_len, bytes[byte_len]]
  Merge table:   n_merges entries of [u32 left_id, u32 right_id, u32 merged_id] (in rank order)

Usage:
  python3 tools/pack_tokenizer.py <model.gguf> <output.rm10tok>
"""
import struct, sys


def main():
    if len(sys.argv) != 3:
        print("usage: pack_tokenizer.py <model.gguf> <output.rm10tok>", file=sys.stderr)
        sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]

    tokens = None
    token_types = None
    merges = None
    eos_id = 151645
    bos_id = 151643

    with open(src, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF"

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)

        for _ in range(nkv):
            k = rstr().decode("utf-8", "replace")
            vt = struct.unpack("<I", f.read(4))[0]
            if vt in (0, 1, 7):
                f.read(1)
            elif vt in (2, 3):
                f.read(2)
            elif vt == 4:
                v = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.eos_token_id":
                    eos_id = v
                elif k == "tokenizer.ggml.bos_token_id":
                    bos_id = v
            elif vt in (5, 6):
                f.read(4)
            elif vt in (10, 11, 12):
                f.read(8)
            elif vt == 8:
                rstr()
            elif vt == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    arr = [rstr() for _ in range(ln)]
                    if k == "tokenizer.ggml.tokens":
                        tokens = arr
                    elif k == "tokenizer.ggml.merges":
                        merges = arr
                else:
                    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
                    raw = f.read(sz * ln)
                    if k == "tokenizer.ggml.token_type":
                        token_types = struct.unpack(f"<{ln}i", raw)

    assert tokens is not None and merges is not None, "missing tokens/merges in GGUF"
    if token_types is None:
        token_types = [1] * len(tokens)

    tok2id = {t: i for i, t in enumerate(tokens)}
    im_start_id = tok2id.get(b"<|im_start|>", 151644)
    im_end_id = tok2id.get(b"<|im_end|>", 151645)

    merge_triples = []
    for m in merges:
        sp = m.find(b" ")
        if sp < 0:
            continue
        a, b = m[:sp], m[sp + 1 :]
        ab = a + b
        ia, ib, iab = tok2id.get(a), tok2id.get(b), tok2id.get(ab)
        if ia is not None and ib is not None and iab is not None:
            merge_triples.append((ia, ib, iab))

    with open(dst, "wb") as out:
        out.write(struct.pack("<8s6I", b"RM10TOK1", len(tokens), len(merge_triples),
                              eos_id, bos_id, im_start_id, im_end_id))
        for t, tt in zip(tokens, token_types):
            assert len(t) < 65536
            out.write(struct.pack("<BH", tt & 0xFF, len(t)))
            out.write(t)
        for ia, ib, iab in merge_triples:
            out.write(struct.pack("<3I", ia, ib, iab))

    import os
    print(f"Wrote {dst}: {os.path.getsize(dst)/1e6:.2f} MB "
          f"(vocab={len(tokens)}, merges={len(merge_triples)}, im_start={im_start_id}, im_end={im_end_id})")


if __name__ == "__main__":
    main()
