"""Minik qwen4exp modeli: resmi HF uygulamasıyla referans logits üretir ve
aynı ağırlıkları m5qwen motorunun okuduğu GGUF düzeninde yazar.

Kullanım (venv içinde, torch + transformers gerekir):
  python tiny_ref.py <çıktı_dizini>
"""
from __future__ import annotations

import math
import os
import struct
import sys

import numpy as np
import torch
from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiny_gguf_writer import write_gguf  # noqa: E402

EOS = 2
VOCAB = 256

_REAL = os.environ.get("TINY_REAL_DIMS") == "1"

CFG = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    num_hidden_layers=4,
    layer_types=(["full_attention"] * 4 if os.environ.get("TINY_LAYERS") == "allattn"
                 else ["linear_attention", "linear_attention", "linear_attention", "full_attention"]),
    full_attention_interval=4,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    moe_intermediate_size=24,
    shared_expert_intermediate_size=24,
    num_experts=4,
    num_experts_per_tok=2,
    hc_count=4,
    hc_lowrank=8,
    ngram_size=3,
    heads_per_ngram=1,
    ngram_vocab_size_base=128,
    make_ngram_vocab_size_divisible_by=32,
    ple_layer_ids=[] if os.environ.get("TINY_LAYERS") == "allattn" else [2],
    ple_conv_kernel_size=4,
    ple_embed_dim=32,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=8,
    indexer_budget=8,
    indexer_compress_ratio=4,
    rms_norm_eps=1e-6,
    output_gate_type="sigmoid",
    max_position_embeddings=512,
    rope_parameters={
        "mrope_interleaved": True,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "rope_type": "default",
    },
    eos_token_id=EOS,
    pad_token_id=0,
    tie_word_embeddings=False,
)

if _REAL:
    # gerçek modelle aynı boyutlar (ağırlıklar yine rastgele)
    CFG.update(
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=8,
        num_experts_per_tok=2,
        hc_lowrank=256,
        heads_per_ngram=8,
        ple_embed_dim=2048,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=8,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                         "partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "rope_type": "default"},
    )


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def v_reorder(t: torch.Tensor, dim: int, num_k: int, v_per_k: int, head_dim: int) -> torch.Tensor:
    """HF grouped v-kafalarını llama.cpp'nin tiled düzenine çevirir."""
    shape = list(t.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [num_k, v_per_k, head_dim] + shape[dim + 1:]
    t = t.reshape(new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(perm).reshape(shape)


def main() -> int:
    outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tinyref"
    os.makedirs(outdir, exist_ok=True)
    torch.manual_seed(1234)

    cfg = Qwen4ExpTextConfig(**CFG)
    model = Qwen4ExpForCausalLM(cfg)
    model.eval()
    # sıfır-başlangıçlı normları ve diğer parametreleri anlamlı hale getir
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.add_(torch.randn_like(p) * 0.02)

    ids = [10, 20, 30, 40, 50, 60, 70, 80]
    inp = torch.tensor([ids])
    with torch.no_grad():
        out = model(inp, output_hidden_states=True)
    logits = out.logits[0, -1].float().numpy()
    logits.astype(np.float32).tofile(os.path.join(outdir, "expected_logits.f32"))
    hfdir = os.path.join(outdir, "hf")
    import shutil
    shutil.rmtree(hfdir, ignore_errors=True)
    os.makedirs(hfdir, exist_ok=True)
    hs = out.hidden_states
    for i, h in enumerate(hs):
        h[0, -1].float().numpy().astype(np.float32).tofile(os.path.join(hfdir, f"{i:02d}_hidden.f32"))
    # katman 0 iç adımları: gerçek ileri geçişe kanca (katman türünden bağımsız)
    with torch.no_grad():
        layer0 = model.model.layers[0]
        caps = {}
        hooks = []
        hooks.append(layer0.attn_hyper_connection.register_forward_hook(
            lambda m, i, o: caps.__setitem__("attn_hc", tuple(t.detach().clone() for t in o))))
        branch = layer0.linear_attn if CFG["layer_types"][0] == "linear_attention" else layer0.self_attn
        hooks.append(branch.register_forward_hook(lambda m, i, o: caps.__setitem__("branch", (o[0] if isinstance(o, tuple) else o).detach().clone())))
        hooks.append(layer0.mlp_hyper_connection.register_forward_hook(
            lambda m, i, o: caps.__setitem__("mlp_hc", tuple(t.detach().clone() for t in o))))
        hooks.append(layer0.mlp.register_forward_hook(lambda m, i, o: caps.__setitem__("mlp", o.detach().clone())))
        hooks.append(layer0.mlp.gate.register_forward_hook(
            lambda m, i, o: caps.__setitem__("gate", tuple(t.detach().clone() for t in o))))
        _ = model(inp)
        for hk in hooks:
            hk.remove()
        def save(name, t):
            t = t[0, -1] if t.dim() >= 2 else t
            t.float().numpy().astype(np.float32).tofile(os.path.join(hfdir, name + ".f32"))
        mixed0, hyper0, inj0 = caps["attn_hc"]
        save("02_attn_mixed_0", mixed0)
        save("03_attn_inject_0", inj0)
        save("04_attn_branch_0", caps["branch"])
        mixed1, hyper1, inj1 = caps["mlp_hc"]
        save("06_ffn_mixed_0", mixed1)
        save("09_ffn_inject_0", inj1)
        save("07_ffn_branch_0", caps["mlp"])
        _, gw, gidx = caps["gate"]
        save("moe_w", gw)
        save("moe_idx", gidx.float())
        save("moe_probs", caps["gate"][0][0].softmax(-1))

    # katman 1 iç adımları (PLE bu katmanda)
    if CFG["ple_layer_ids"]:
        with torch.no_grad():
            layer = model.model.layers[1]
            h = hs[1]
            ple_out = layer.ple(h, inp, None)
            (h + ple_out)[0, -1].float().numpy().astype(np.float32).tofile(os.path.join(hfdir, "01_ple_res.f32"))
            mixed, hyper, inj = layer.attn_hyper_connection(h + ple_out)
            mixed[0, -1].float().numpy().astype(np.float32).tofile(os.path.join(hfdir, "02_attn_mixed_1.f32"))
            inj[0, -1].float().numpy().astype(np.float32).tofile(os.path.join(hfdir, "03_attn_inject_1.f32"))
            import math as _math
            hc_n, hidden_n = CFG["hc_count"], CFG["hidden_size"]
            emb = layer.ple.ple_embedding(inp, None)
            kn = layer.ple.norm_key(layer.ple.key_proj(emb)).unflatten(-1, (hc_n, hidden_n))
            val = layer.ple.value_proj(emb)
            qn = layer.ple.norm_query(h).unflatten(-1, (hc_n, hidden_n))
            g = (kn * qn).sum(-1, keepdim=True) / _math.sqrt(hidden_n)
            g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
            gv = torch.sigmoid(g) * val.unsqueeze(-2)
            gvn = layer.ple.norm_conv(gv.flatten(-2))
            gv_flat = gv.flatten(-2)
            cv = layer.ple._short_conv(gvn, None)
            for nm, t in [("ple_key", kn.flatten(-2)), ("ple_value", val), ("ple_query", qn.flatten(-2)),
                          ("ple_gated", gv_flat), ("ple_norm", gvn), ("ple_conv_raw", cv)]:
                t[0, -1].float().numpy().astype(np.float32).tofile(os.path.join(hfdir, nm + ".f32"))
    print("top5:", np.argsort(-logits)[:5], "logit std:", float(logits.std()))

    sd_raw = model.state_dict()
    sd = {k: v.detach().float() for k, v in sd_raw.items()}
    for k in sd:
        print("KEY", k, tuple(sd[k].shape))
    tensors: dict[str, torch.Tensor] = {}

    def put(name: str, t: torch.Tensor) -> None:
        tensors[name] = t

    h = CFG["hidden_size"]
    hc = CFG["hc_count"]
    nk = CFG["linear_num_key_heads"]
    nv = CFG["linear_num_value_heads"]
    vpk = nv // nk
    vdim = CFG["linear_value_head_dim"]
    kdim = CFG["linear_key_head_dim"]
    hd = CFG["head_dim"]

    def norm(name: str, t: torch.Tensor) -> torch.Tensor:
        # dönüştürücü: *norm.weight için +1 (linear_attn.norm hariç)
        return t + 1.0

    put("token_embd.weight", sd["model.embed_tokens.weight"])
    put("output.weight", sd["lm_head.weight"])
    put("output_hc_norm.weight", norm("x", sd["model.hyper_connection_mixer.hc_norm.weight"]))
    put("output_hc_down.weight", sd["model.hyper_connection_mixer.input_mix_weight_down.weight"])
    put("output_hc_up.weight", sd["model.hyper_connection_mixer.input_mix_weight_up.weight"])
    if CFG["ple_layer_ids"]:
        put("per_layer_token_embd.weight", sd[[k for k in sd if k.endswith("ngram_embedding.weight")][0]])

    for il in range(CFG["num_hidden_layers"]):
        p = f"blk.{il}."
        src = f"model.layers.{il}."
        # HC
        for tag, hc_tag in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            put(p + tag + "_norm.weight", norm("x", sd[src + hc_tag + ".hc_norm.weight"]))
            down = sd[src + hc_tag + ".input_mix_weight_down.weight"]
            inj = sd[src + hc_tag + ".block_inject_weight.weight"]
            put(p + tag + "_down_inject.weight", torch.cat([down, inj], dim=0))
            put(p + tag + "_up.weight", sd[src + hc_tag + ".input_mix_weight_up.weight"])
        # MoE
        mlp = src + "mlp."
        put(p + "ffn_gate_inp.weight", sd[mlp + "gate.weight"])
        put(p + "ffn_gate_inp_shexp.weight", sd[mlp + "shared_expert_gate.weight"].reshape(-1))
        gu = sd[mlp + "experts.gate_up_proj"]  # [n_exp, 2*ff, hidden]
        ff = gu.shape[1] // 2
        put(p + "ffn_gate_exps.weight", gu[:, :ff, :])
        put(p + "ffn_up_exps.weight", gu[:, ff:, :])
        put(p + "ffn_down_exps.weight", sd[mlp + "experts.down_proj"])
        put(p + "ffn_gate_shexp.weight", sd[mlp + "shared_expert.gate_proj.weight"])
        put(p + "ffn_up_shexp.weight", sd[mlp + "shared_expert.up_proj.weight"])
        put(p + "ffn_down_shexp.weight", sd[mlp + "shared_expert.down_proj.weight"])

        if CFG["layer_types"][il] == "linear_attention":
            la = src + "linear_attn."
            qkv = sd[la + "in_proj_qkv.weight"]  # [2*key+value, hidden]
            z = sd[la + "in_proj_z.weight"]
            kd2 = qkv.shape[0] - (2 * 16 * 2 if False else 0)
            key_dim = kdim * nk
            val_dim = vdim * nv
            assert qkv.shape[0] == 2 * key_dim + val_dim, (qkv.shape, key_dim, val_dim)
            q_part = qkv[:key_dim]
            k_part = qkv[key_dim:2 * key_dim]
            v_part = qkv[2 * key_dim:]
            v_part = v_reorder(v_part, 0, nk, vpk, vdim)
            z = v_reorder(z, 0, nk, vpk, vdim)
            put(p + "attn_qkv_gate.weight", torch.cat([torch.cat([q_part, k_part, v_part]), z], dim=0))
            b = sd[la + "in_proj_b.weight"]
            a = sd[la + "in_proj_a.weight"]
            put(p + "ssm_beta_alpha.weight", torch.cat([v_reorder(b, 0, nk, vpk, 1), v_reorder(a, 0, nk, vpk, 1)], dim=0))
            conv = sd[la + "conv1d.weight"].squeeze(1)  # [conv_dim, K]
            cv = conv[2 * key_dim:]
            cv = v_reorder(cv, 0, nk, vpk, vdim)
            put(p + "ssm_conv1d.weight", torch.cat([conv[:2 * key_dim], cv]))
            put(p + "ssm_dt.bias", v_reorder(sd[la + "dt_bias"], 0, nk, vpk, 1))
            put(p + "ssm_a", v_reorder(-torch.exp(sd[la + "A_log"]), 0, nk, vpk, 1))
            put(p + "ssm_norm.weight", sd[la + "norm.weight"])
            put(p + "ssm_out.weight", v_reorder(sd[la + "out_proj.weight"], 1, nk, vpk, vdim))
        else:
            sa = src + "self_attn."
            put(p + "attn_q.weight", sd[sa + "q_proj.weight"])
            put(p + "attn_k.weight", sd[sa + "k_proj.weight"])
            put(p + "attn_v.weight", sd[sa + "v_proj.weight"])
            put(p + "attn_output.weight", sd[sa + "o_proj.weight"])
            put(p + "attn_q_norm.weight", norm("x", sd[sa + "q_norm.weight"]))
            put(p + "attn_k_norm.weight", norm("x", sd[sa + "k_norm.weight"]))
            idx_w = sd[sa + "indexer.index_qk_proj.weight"]
            n_q = CFG["indexer_n_heads"] * CFG["indexer_head_dim"]
            put(p + "indexer.q_proj.weight", idx_w[:n_q])
            put(p + "indexer.k_proj.weight", idx_w[n_q:])
            put(p + "indexer.q_norm.weight", norm("x", sd[sa + "indexer.q_layernorm.weight"]))
            put(p + "indexer.k_norm.weight", norm("x", sd[sa + "indexer.k_layernorm.weight"]))

        if il == 1 and CFG["ple_layer_ids"]:
            ple = src + "ple."
            put(p + "ple_key.weight", sd[ple + "key_proj.weight"])
            put(p + "ple_value.weight", sd[ple + "value_proj.weight"])
            put(p + "ple_norm_key.weight", norm("x", sd[ple + "norm_key.weight"]))
            put(p + "ple_norm_query.weight", norm("x", sd[ple + "norm_query.weight"]))
            put(p + "ple_norm_conv.weight", norm("x", sd[ple + "norm_conv.weight"]))
            put(p + "ple_conv1d.weight", sd[ple + "conv1d.weight"].squeeze(1))

    # metadata
    n_heads = (CFG["ngram_size"] - 1) * CFG["heads_per_ngram"]
    head_vocab_sizes, head_offsets, total = [], [], 0
    base = CFG["ngram_vocab_size_base"]
    prime = base - 1
    for i in range(n_heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        head_vocab_sizes.append(prime)
        head_offsets.append(total)
        total += prime
    pad = CFG["make_ngram_vocab_size_divisible_by"]
    total_padded = (total + pad - 1) // pad * pad

    meta = {
        "general.architecture": "qwen4exp",
        "general.name": "tiny-qwen4exp",
        "qwen4exp.block_count": 4,
        "qwen4exp.embedding_length": h,
        "qwen4exp.embedding_length_per_layer_input": CFG["ple_embed_dim"] // n_heads,
        "qwen4exp.attention.head_count": CFG["num_attention_heads"],
        "qwen4exp.attention.head_count_kv": CFG["num_key_value_heads"],
        "qwen4exp.attention.key_length": hd,
        "qwen4exp.attention.value_length": hd,
        "qwen4exp.attention.layer_norm_rms_epsilon": CFG["rms_norm_eps"],
        "qwen4exp.attention.compress_ratios": [4 if t == "full_attention" else 0 for t in CFG["layer_types"]],
        "qwen4exp.attention.recurrent_layers": [t == "linear_attention" for t in CFG["layer_types"]],
        "qwen4exp.attention.indexer.head_count": CFG["indexer_n_heads"],
        "qwen4exp.attention.indexer.key_length": CFG["indexer_head_dim"],
        "qwen4exp.attention.indexer.top_k": CFG["indexer_budget"],
        "qwen4exp.expert_count": CFG["num_experts"],
        "qwen4exp.expert_used_count": CFG["num_experts_per_tok"],
        "qwen4exp.expert_feed_forward_length": CFG["moe_intermediate_size"],
        "qwen4exp.expert_shared_feed_forward_length": CFG["shared_expert_intermediate_size"],
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.hyper_connection.count": hc,
        "qwen4exp.hyper_connection.low_rank": CFG["hc_lowrank"],
        "qwen4exp.nextn_predict_layers": 0,
        **({"qwen4exp.ple.conv_kernel": CFG["ple_conv_kernel_size"],
            "qwen4exp.ple.heads_per_ngram": CFG["heads_per_ngram"],
            "qwen4exp.ple.ngram_size": CFG["ngram_size"],
            "qwen4exp.ple.eos_token_id": EOS,
            "qwen4exp.ple.head_offsets": head_offsets,
            "qwen4exp.ple.head_vocab_sizes": head_vocab_sizes,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.ple.layer_multipliers": [int(x) for x in sd_raw[[k for k in sd_raw if k.endswith("layer_multipliers")][0]].tolist()]}
           if CFG["ple_layer_ids"] else {}),
        "qwen4exp.rope.dimension_count": int(hd * 0.25),
        "qwen4exp.rope.dimension_sections": CFG["rope_parameters"]["mrope_section"] + [0],
        "qwen4exp.rope.freq_base": CFG["rope_parameters"]["rope_theta"],
        "qwen4exp.ssm.conv_kernel": CFG["linear_conv_kernel_dim"],
        "qwen4exp.ssm.group_count": nk,
        "qwen4exp.ssm.inner_size": vdim * nv,
        "qwen4exp.ssm.state_size": vdim,
        "qwen4exp.ssm.time_step_rank": nv,
        "qwen4exp.context_length": 512,
        "tokenizer.ggml.eos_token_id": EOS,
    }

    shapes = {}
    for name, t in tensors.items():
        # tensörler HF tarafında [out, in] düzeninde tutuldu; GGUF [in, out] ister
        # (dikkat: 3B uzman tensörleri zaten permute edildi)
        shapes[name] = tuple(int(x) for x in t.shape)

    # GGML [ne0, ne1] satır düzeni, HF'nin [out, in] belleğiyle bayt bayt aynıdır;
    # yalnız boyut metadata'sı ters çevrilir. Uzman tensörleri zaten [in, ffn, exp] düzeninde.
    def gguf_shape(name: str, t: torch.Tensor) -> tuple:
        if t.dim() == 1:
            return tuple(int(x) for x in t.shape)
        return tuple(int(x) for x in reversed(t.shape))

    final = {}
    for name, t in tensors.items():
        g = t.contiguous()
        final[name] = g
        shapes[name] = gguf_shape(name, g)

    # ple tablosu satır sayısı: dolgulu toplam
    if CFG["ple_layer_ids"]:
        pl = final["per_layer_token_embd.weight"]
        final["per_layer_token_embd.weight"] = pl[: total_padded] if pl.numel() else pl
        shapes["per_layer_token_embd.weight"] = (CFG["ple_embed_dim"] // n_heads, total_padded)

    write_gguf(os.path.join(outdir, "tiny.gguf"), meta,
               {k: v.reshape(-1).float().numpy() for k, v in final.items()}, shapes)
    with open(os.path.join(outdir, "ids.txt"), "w") as f:
        f.write(" ".join(str(i) for i in ids))
    print("yazıldı:", outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
