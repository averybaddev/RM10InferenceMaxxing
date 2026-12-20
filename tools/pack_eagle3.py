#!/usr/bin/env python3
"""Quantize and pack an EAGLE-3 safetensors checkpoint (BF16) into RM10E3v1 (.rm10e3)
using the exact same HTP 32x32 tiled Q4_0 layout as RM10v003.

Usage:
  python3 tools/pack_eagle3.py <eagle3_dir> <output.rm10e3>
"""
import json, os, struct, sys
import numpy as np

HEADER_BYTES = 4096


def align(x, a=128):
    return (x + a - 1) & ~(a - 1)


def bf16_to_f32(raw_bytes, shape):
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def quantize_pack_htp_q40(w_f32):
    """Quantize [M, K] FP32 -> [M/32, K/32] HTP 32x32 tiled Q4_0 (576 B/tile)."""
    M, K = w_f32.shape
    assert M % 32 == 0 and K % 32 == 0, f"shape {w_f32.shape} not multiple of 32"
    n_ct, n_kt = M // 32, K // 32
    out = np.empty((n_ct, n_kt, 576), dtype=np.uint8)
    # Process 8 ct-stripes (256 rows) at a time to keep RAM tiny
    for ct0 in range(0, n_ct, 8):
        ct1 = min(ct0 + 8, n_ct)
        nc = ct1 - ct0
        blk = w_f32[ct0 * 32 : ct1 * 32].reshape(nc, 32, n_kt, 32)
        blk = np.transpose(blk, (0, 2, 1, 3))  # [nc, n_kt, 32, 32]
        # Exact GGML Q4_0 block scale: signed max-abs element / -8.0
        idx = np.argmax(np.abs(blk), axis=-1, keepdims=True)
        maxv = np.take_along_axis(blk, idx, axis=-1)  # [nc, n_kt, 32, 1]
        d = maxv / -8.0
        id_ = np.where(d != 0.0, 1.0 / d, 0.0)
        q = np.clip(np.floor(blk * id_ + 8.5), 0, 15).astype(np.uint8)
        d_f16 = d.squeeze(-1).astype(np.float16).view(np.uint8).reshape(nc, n_kt, 64)
        out[ct0:ct1, :,   0:128] = ((q[:, :, :,  4:8]  << 4) | q[:, :, :,  0:4]).reshape(nc, n_kt, 128)
        out[ct0:ct1, :, 128:256] = ((q[:, :, :, 12:16] << 4) | q[:, :, :,  8:12]).reshape(nc, n_kt, 128)
        out[ct0:ct1, :, 256:384] = ((q[:, :, :, 20:24] << 4) | q[:, :, :, 16:20]).reshape(nc, n_kt, 128)
        out[ct0:ct1, :, 384:512] = ((q[:, :, :, 28:32] << 4) | q[:, :, :, 24:28]).reshape(nc, n_kt, 128)
        out[ct0:ct1, :, 512:576] = d_f16
    return out.tobytes()


def main():
    if len(sys.argv) != 3:
        print("usage: pack_eagle3.py <eagle3_dir> <output.rm10e3>", file=sys.stderr)
        sys.exit(1)
    src_dir, dst_path = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    st_path = os.path.join(src_dir, "model.safetensors")

    dim = int(cfg["hidden_size"])
    ff = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    draft_vocab = int(cfg["draft_vocab_size"])
    target_vocab = int(cfg["vocab_size"])
    rms_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    n_target_layers = int(cfg.get("max_window_layers", 36))
    taps = [1, n_target_layers // 2 - 1, n_target_layers - 4]  # SpecForge default [1, 17, 32]

    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen

        def load_raw(name):
            info = hdr[name]
            f.seek(base + info["data_offsets"][0])
            return f.read(info["data_offsets"][1] - info["data_offsets"][0]), info["dtype"], tuple(info["shape"])

        def load_f32(name):
            raw, dt, shp = load_raw(name)
            if dt == "BF16":
                return bf16_to_f32(raw, shp)
            if dt == "F32":
                return np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
            if dt == "F16":
                return np.frombuffer(raw, dtype=np.float16).reshape(shp).astype(np.float32)
            raise ValueError(f"unsupported dtype {dt} for {name}")

        # Pre-resolve d2t -> target_id[draft_vocab] (int32)
        d2t_raw, d2t_dt, d2t_shp = load_raw("d2t")
        d2t = np.frombuffer(d2t_raw, dtype=np.int64 if d2t_dt == "I64" else np.int32).reshape(d2t_shp)
        d2t_target = (np.arange(draft_vocab, dtype=np.int64) + d2t).astype(np.int32)
        assert d2t_target.min() >= 0 and d2t_target.max() < target_vocab

        parts = []
        offsets = {}
        cur_off = HEADER_BYTES

        def add(key, data_bytes):
            nonlocal cur_off
            cur_off = align(cur_off, 128)
            offsets[key] = cur_off
            parts.append((cur_off, data_bytes))
            cur_off += len(data_bytes)
            print(f"  {key:28s} @ {offsets[key]:10d}  ({len(data_bytes)/1e6:6.2f} MB)")

        print(f"Packing EAGLE-3: dim={dim} ff={ff} heads={n_heads}/{n_kv} hd={head_dim} "
              f"draft_vocab={draft_vocab} taps={taps}")
        add("d2t_target", d2t_target.tobytes())
        add("input_layernorm", load_f32("midlayer.input_layernorm.weight").tobytes())
        add("hidden_norm", load_f32("midlayer.hidden_norm.weight").tobytes())
        add("post_attn_norm", load_f32("midlayer.post_attention_layernorm.weight").tobytes())
        add("out_norm", load_f32("norm.weight").tobytes())

        for key, st_name in [
            ("w_fc",   "fc.weight"),
            ("w_q",    "midlayer.self_attn.q_proj.weight"),
            ("w_k",    "midlayer.self_attn.k_proj.weight"),
            ("w_v",    "midlayer.self_attn.v_proj.weight"),
            ("w_o",    "midlayer.self_attn.o_proj.weight"),
            ("w_gate", "midlayer.mlp.gate_proj.weight"),
            ("w_up",   "midlayer.mlp.up_proj.weight"),
            ("w_down", "midlayer.mlp.down_proj.weight"),
            ("lm_head","lm_head.weight"),
        ]:
            w = load_f32(st_name)
            add(key, quantize_pack_htp_q40(w))

    # Build 4096-byte header matching rm10_eagle3_header_t
    hdr_bytes = struct.pack(
        "<8sIIIIIIIIIff3I14Q",
        b"RM10E3v1",
        1,              # version
        dim,
        ff,
        n_heads,
        n_kv,
        head_dim,
        draft_vocab,
        target_vocab,
        0,              # reserved
        rms_eps,
        rope_theta,
        taps[0], taps[1], taps[2],
        offsets["d2t_target"],
        offsets["input_layernorm"],
        offsets["hidden_norm"],
        offsets["post_attn_norm"],
        offsets["out_norm"],
        offsets["w_fc"],
        offsets["w_q"],
        offsets["w_k"],
        offsets["w_v"],
        offsets["w_o"],
        offsets["w_gate"],
        offsets["w_up"],
        offsets["w_down"],
        offsets["lm_head"],
    )
    assert len(hdr_bytes) <= HEADER_BYTES
    hdr_padded = hdr_bytes + b"\x00" * (HEADER_BYTES - len(hdr_bytes))

    with open(dst_path, "wb") as out_f:
        out_f.write(hdr_padded)
        pos = HEADER_BYTES
        for off, data in parts:
            if off > pos:
                out_f.write(b"\x00" * (off - pos))
            out_f.write(data)
            pos = off + len(data)
    print(f"Wrote {dst_path}: {pos / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
