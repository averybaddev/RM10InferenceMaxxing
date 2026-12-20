#!/usr/bin/env python3
"""Pack a Qwen3 GGUF (Q4_0 + Q4_1 + Q6_K) into zero-copy 4-row-interleaved .rm10 format.

Streaming conversion: reads one tensor at a time so peak RAM stays well under 1 GB.
Usage:
  python3 tools/pack_rm10.py <input.gguf> <output.rm10>
"""
import mmap, os, struct, sys
import numpy as np

GGML_TYPES = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 8: ("Q8_0", 34, 32), 14: ("Q6_K", 210, 256),
}
HEADER_BYTES = 4096
MAX_LAYERS = 64


def align(x, a=64):
    return (x + a - 1) & ~(a - 1)


def parse_gguf(path):
    kv = {}
    tensors = {}
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"not GGUF: {magic}"

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return struct.unpack("<?", f.read(1))[0]
            if t == 8: return rstr()
            if t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                if ln > 64:
                    if et == 8:
                        for _ in range(ln):
                            rstr()
                    else:
                        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
                        f.seek(sz * ln, 1)
                    return None
                return [rval(et) for _ in range(ln)]
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unknown kv type {t}")

        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = rval(vt)
            if v is not None:
                kv[k] = v

        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tid = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tname, bsz, blen = GGML_TYPES[tid]
            ne = 1
            for d in dims:
                ne *= d
            nb = (ne // blen) * bsz
            tensors[name] = (dims, tname, off, nb)

        al = kv.get("general.alignment", 32)
        data_start = align(f.tell(), al)
    return kv, tensors, data_start


def pack_q40_4row(raw_bytes, M, K):
    """Repack [M, K/32] GGUF block_q4_0 (2B d + 16B qs) -> [M/4, K/32] rm10_q40_4row_t (64B qs + 8B d)."""
    assert M % 4 == 0 and K % 32 == 0
    nb = K // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(M // 4, 4, nb, 18)
    # Transpose to [M/4, nb, 4, 18]
    t = np.transpose(arr, (0, 2, 1, 3))
    out = np.empty((M // 4, nb, 72), dtype=np.uint8)
    out[:, :, 0:64] = t[:, :, :, 2:18].reshape(M // 4, nb, 64)
    out[:, :, 64:72] = t[:, :, :, 0:2].reshape(M // 4, nb, 8)
    return out.tobytes()


def pack_q41_4row(raw_bytes, M, K):
    """Repack [M, K/32] GGUF block_q4_1 (2B d + 2B m + 16B qs) -> [M/4, K/32] rm10_q41_4row_t (64B qs + 8B d + 8B m)."""
    assert M % 4 == 0 and K % 32 == 0
    nb = K // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(M // 4, 4, nb, 20)
    t = np.transpose(arr, (0, 2, 1, 3))
    out = np.empty((M // 4, nb, 80), dtype=np.uint8)
    out[:, :, 0:64] = t[:, :, :, 4:20].reshape(M // 4, nb, 64)
    out[:, :, 64:72] = t[:, :, :, 0:2].reshape(M // 4, nb, 8)
    out[:, :, 72:80] = t[:, :, :, 2:4].reshape(M // 4, nb, 8)
    return out.tobytes()


def pack_gate_up_interleaved(gate_raw, up_raw, hidden_dim, dim):
    """Interleave gate and up per 4-row tile: for each r4 in [0..hidden_dim/4), [gate_tile(nb*72B), up_tile(nb*72B)]."""
    assert hidden_dim % 4 == 0 and dim % 32 == 0
    nb = dim // 32
    g = np.frombuffer(pack_q40_4row(gate_raw, hidden_dim, dim), dtype=np.uint8).reshape(hidden_dim // 4, nb * 72)
    u = np.frombuffer(pack_q40_4row(up_raw, hidden_dim, dim), dtype=np.uint8).reshape(hidden_dim // 4, nb * 72)
    out = np.empty((hidden_dim // 4, 2, nb * 72), dtype=np.uint8)
    out[:, 0, :] = g
    out[:, 1, :] = u
    return out.tobytes()


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.gguf> <output.rm10>", file=sys.stderr)
        sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]
    kv, tensors, data_start = parse_gguf(src)
    assert kv["general.architecture"] == "qwen3", f"expected qwen3, got {kv['general.architecture']}"

    n_layers   = int(kv["qwen3.block_count"])
    dim        = int(kv["qwen3.embedding_length"])
    hidden_dim = int(kv["qwen3.feed_forward_length"])
    n_heads    = int(kv["qwen3.attention.head_count"])
    n_kv_heads = int(kv["qwen3.attention.head_count_kv"])
    head_dim   = int(kv["qwen3.attention.key_length"])
    eos_token  = int(kv.get("tokenizer.ggml.eos_token_id", 151645))
    rms_eps    = float(kv["qwen3.attention.layer_norm_rms_epsilon"])
    rope_theta = float(kv["qwen3.rope.freq_base"])
    embd_dims, embd_type, embd_off, embd_nb = tensors["token_embd.weight"]
    assert embd_type == "Q6_K" and embd_dims[0] == dim
    vocab_size = int(embd_dims[1])

    print(f"Packing Qwen3: layers={n_layers} dim={dim} hidden={hidden_dim} heads={n_heads}/{n_kv_heads}x{head_dim} vocab={vocab_size}")

    layer_down_type = [0] * MAX_LAYERS
    off_layers = [0] * MAX_LAYERS

    with open(src, "rb") as fin, open(dst, "wb") as fout:
        mm = mmap.mmap(fin.fileno(), 0, access=mmap.ACCESS_READ)

        def read_t(name):
            dims, tname, off, nb = tensors[name]
            a = data_start + off
            return dims, tname, mm[a:a + nb]

        def write_aligned(blob):
            pos = fout.tell()
            pad = align(pos, 64) - pos
            if pad:
                fout.write(b"\x00" * pad)
            start = fout.tell()
            fout.write(blob)
            end = fout.tell()
            pad2 = align(end, 64) - end
            if pad2:
                fout.write(b"\x00" * pad2)
            return start

        # Reserve header
        fout.write(b"\x00" * HEADER_BYTES)

        for l in range(n_layers):
            off_layers[l] = align(fout.tell(), 64)
            fout.seek(off_layers[l])

            _, t_an, b_an = read_t(f"blk.{l}.attn_norm.weight")
            _, t_qn, b_qn = read_t(f"blk.{l}.attn_q_norm.weight")
            _, t_kn, b_kn = read_t(f"blk.{l}.attn_k_norm.weight")
            assert t_an == "F32" and t_qn == "F32" and t_kn == "F32"
            write_aligned(b_an)
            write_aligned(b_qn)
            write_aligned(b_kn)

            # Fused QKV: [Q(4096); K(1024); V(1024)] -> 6144 x 2560 Q4_0_4row
            _, t_q, b_q = read_t(f"blk.{l}.attn_q.weight")
            _, t_k, b_k = read_t(f"blk.{l}.attn_k.weight")
            _, t_v, b_v = read_t(f"blk.{l}.attn_v.weight")
            assert t_q == "Q4_0" and t_k == "Q4_0" and t_v == "Q4_0"
            qkv_packed = (
                pack_q40_4row(b_q, n_heads * head_dim, dim) +
                pack_q40_4row(b_k, n_kv_heads * head_dim, dim) +
                pack_q40_4row(b_v, n_kv_heads * head_dim, dim)
            )
            write_aligned(qkv_packed)

            # O_proj: [dim x (n_heads*head_dim)] Q4_0_4row
            _, t_o, b_o = read_t(f"blk.{l}.attn_output.weight")
            assert t_o == "Q4_0"
            write_aligned(pack_q40_4row(b_o, dim, n_heads * head_dim))

            # FFN norm
            _, t_fn, b_fn = read_t(f"blk.{l}.ffn_norm.weight")
            assert t_fn == "F32"
            write_aligned(b_fn)

            # Fused interleaved Gate+Up: [hidden_dim/4] pairs of (gate_4row, up_4row)
            _, t_g, b_g = read_t(f"blk.{l}.ffn_gate.weight")
            _, t_u, b_u = read_t(f"blk.{l}.ffn_up.weight")
            assert t_g == "Q4_0" and t_u == "Q4_0"
            write_aligned(pack_gate_up_interleaved(b_g, b_u, hidden_dim, dim))

            # FFN down: Q4_1 or Q4_0
            _, t_d, b_d = read_t(f"blk.{l}.ffn_down.weight")
            if t_d == "Q4_0":
                layer_down_type[l] = 0
                write_aligned(pack_q40_4row(b_d, dim, hidden_dim))
            elif t_d == "Q4_1":
                layer_down_type[l] = 1
                write_aligned(pack_q41_4row(b_d, dim, hidden_dim))
            else:
                raise ValueError(f"unsupported ffn_down type {t_d} on layer {l}")

            if (l + 1) % 6 == 0 or l == n_layers - 1:
                print(f"  packed layers 0..{l} ({fout.tell() / 1e6:.1f} MB)")

        # Final norm + Q6_K token_embd (LM head)
        _, t_on, b_on = read_t("output_norm.weight")
        assert t_on == "F32"
        off_out_norm = write_aligned(b_on)
        _, _, b_embd = read_t("token_embd.weight")
        off_tok_embd = write_aligned(b_embd)
        file_size = fout.tell()

        # Write header at offset 0 (matches rm10_header_t exact C layout)
        hdr = struct.pack(
            "<8s9Iff4I64I64QQQQ",
            b"RM10v001", 1, n_layers, dim, hidden_dim, n_heads, n_kv_heads, head_dim,
            vocab_size, eos_token, rms_eps, rope_theta,
            0, 0, 0, 0,
            *layer_down_type,
            *off_layers,
            off_out_norm, off_tok_embd, file_size,
        )
        assert len(hdr) <= HEADER_BYTES
        fout.seek(0)
        fout.write(hdr)
        mm.close()

    print(f"Done: {dst} ({file_size / 1e9:.4f} GB, {file_size / (1<<30):.4f} GiB)")


if __name__ == "__main__":
    main()
