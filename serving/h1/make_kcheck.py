#!/usr/bin/env python3
"""Build serving/h1/kcheck_h1.py: the H1 core (kernels + muse_spark_h1_moe.py up to the SGLang-glue marker) embedded
verbatim in one kernel-track file, plus a thin prepare/kernel_fn adaptor for muse_moe_w4a16.

Port for SGLang v0.5.23 (297e54fd): the modules now live in layers/muse_spark/. The generated files import the
v0.5.23 module paths and, if the kernel-track image is still the a55ab7d5 one, alias them to the old paths first
(test-only shim, never part of the serving patch).

Usage: python3 serving/h1/make_kcheck.py [--glue]   (from the dojo-v0523-h1 worktree root)
"""
import os
import sys

GLUE = "--glue" in sys.argv  # KH2: embed the SGLang glue too and drive setup_model on fake MoE modules

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYERS = os.path.join(ROOT, "ref/sglang-h1/python/sglang/srt/layers/muse_spark")
MARKER = "# ---- SGLang glue"

kern = open(os.path.join(LAYERS, "muse_spark_h1_kernels.py")).read()
core = open(os.path.join(LAYERS, "muse_spark_h1_moe.py")).read()
if not GLUE:
    core = core[: core.index(MARKER)]
a = core.index("from sglang.srt.layers.muse_spark.muse_spark_h1_kernels import (")
b = core.index(")\n", a) + 2
core = core[:a] + core[b:]

SHIM = r'''
# ================================================================================================
# Import shim (check only): v0.5.23 module paths, aliased to the a55ab7d5 ones when this image predates the move.
# ================================================================================================
import importlib as _importlib
import sys as _sys

for _new, _old in (
    ("sglang.srt.layers.muse_spark.muse_spark_fp4_moe", "sglang.srt.layers.muse_spark_fp4_moe"),
    ("sglang.srt.layers.muse_spark.muse_spark_layers", "sglang.srt.layers.muse_spark_layers"),
    ("sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton",
     "sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton"),
):
    try:
        _importlib.import_module(_new)
    except ImportError:
        try:
            _sys.modules[_new] = _importlib.import_module(_old)
        except ImportError:
            pass
'''

ADAPTOR = r'''
# ================================================================================================
# KH1 adaptor (kernel track, check only: never submitted). kernel_fn = the H1 forward route (graph-safe, route from
# M only). Build, packing, scale scan, self-tests and timing run in prepare() only (untimed).
# ================================================================================================
KH1_CAPTURE_BS = tuple(range(1, 9)) + tuple(range(10, 33, 2))  # v0.5.23 list for --cuda-graph-max-bs 32
KH1_DRAFT_TOKENS = 8


def _natives(weights, start, count):
    sl = slice(start, start + count)
    gs = weights["w13_gs"][sl].float()
    return Natives(
        w13=weights["w13"][sl], sf13=weights["w13_sf"][sl], gs13=torch.stack((gs, gs), dim=1).contiguous(),
        w2=weights["w2"][sl], sf2=weights["w2_sf"][sl], gs2=weights["w2_gs"][sl].float().contiguous(),
        nw=(weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous(), eps=POST_NORM_EPS,
        local_start=start)


def prepare(weights):
    t0 = time.time()
    dev = weights["w13"].device
    nat = _natives(weights, 0, N_LOCAL)
    state = {"ok": False, "nat": nat}
    state["bank"] = marlin_bank(nat)  # stock fallback for kernel_fn
    try:
        t1 = time.time()
        state["ext"] = build_ext()
        _log(f"build {time.time() - t1:.1f}s MAX_M={MAX_M}")
        state["ws"] = Workspace(dev)
        _log(f"workspace {state['ws'].nbytes()} bytes")
        t1 = time.time()
        bad13 = scan_scales(nat.w13, nat.sf13)
        bad2 = scan_scales(nat.w2, nat.sf2)
        nbad = int(bad13 + bad2)
        torch.cuda.synchronize()
        _log(f"scale scan {time.time() - t1:.2f}s unsafe scales {nbad}")
        t1 = time.time()
        layer = pack_layer(nat.w13, nat.sf13, nat.w2, nat.sf2, nat.gs13[:, 0], nat.gs2, nat.nw, 0)
        torch.cuda.synchronize()
        _log(f"pack one layer {time.time() - t1:.3f}s")
        state["layer"] = layer
        t1 = time.time()
        eager_ms, graph_ms = default_test_ms(KH1_CAPTURE_BS, KH1_DRAFT_TOKENS)
        ok, worst, lines = self_test_full(state["ext"], state["ws"], layer, nat, eager_ms, graph_ms, profile=True)
        for ln in lines:
            _log("selftest " + ln)
        _log(f"selftest full {'PASS' if ok else 'FAIL'} worst ours/marlin L2 {worst:.2f} in {time.time() - t1:.1f}s")
        t1 = time.time()
        qok, qerr = self_test_quick(state["ext"], state["ws"], layer, nat)
        _log(f"selftest quick {'PASS' if qok else 'FAIL'} max L2 {qerr:.2e} in {time.time() - t1:.2f}s")
        v13, v2, s13, s2 = native_views(layer)
        _log(f"native views {tuple(v13.shape)} {tuple(v2.shape)} {tuple(s13.shape)} {s13.dtype} {tuple(s2.shape)}")
        state["ok"] = ok and qok and nbad == 0
    except Exception as exc:  # noqa: BLE001
        import traceback
        _log("FAILED: " + traceback.format_exc()[-3000:])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _log(f"route={'ours' if state['ok'] else 'marlin'} prepare total {time.time() - t0:.1f}s")
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    if state["ok"] and cfg["local_start"] == 0 and cfg["local_count"] == N_LOCAL:
        return forward(state["ext"], state["ws"], state["layer"], x, ids, tw)
    return marlin_forward(state["bank"], state["nat"], x, ids.to(torch.int32), tw.to(torch.float32))
'''

ADAPTOR_GLUE = r'''
# ================================================================================================
# KH2 adaptor (check only): runs the real setup_model() on two fake MuseSpark1xMoE layers built from the stock SGLang
# classes and this problem's weights (TP world 1), then kernel_fn = experts_forward on the committed layer 0.
# Server-arg and env readers are replaced: the kernel track has no server context.
# ================================================================================================
class _PrintLogger:
    def info(self, fmt, *args):
        _log(str(fmt % args if args else fmt).removeprefix("[H1] "))


logger = _PrintLogger()


class _FakeTP:
    world_size = 1
    rank_in_group = 0
    cpu_group = None


def _tp():
    return _FakeTP()


def _enabled():
    return True


def _profile_enabled():
    return True


def _forced_marlin_layers():
    return set()


def _concurrency_hazard():
    return ""


def _test_ms():
    return default_test_ms(tuple(range(1, 9)) + tuple(range(10, 33, 2)), 8)


def _fake_moe(weights, start, layer_idx):
    from torch import nn
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    from sglang.srt.models.muse_spark import MuseSpark1xMoE

    sl = slice(start, start + N_LOCAL)
    ex = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    nn.Module.__init__(ex)
    ex.use_marlin, ex._fused_finalize_op = True, None
    ex.num_local_experts, ex.global_num_experts, ex.local_expert_offset = N_LOCAL, N_EXPERTS, 0
    ex.hidden_size, ex.intermediate_size_per_partition, ex.top_k = H, I, TOP_K
    ex._post_expert_norm, ex._post_expert_norm_eps, ex._post_expert_norm_weight_first = None, 1e-8, True
    ex._post_expert_norm_weight = None
    gs = weights["w13_gs"][sl].float()
    for name, t in (("gate_up_proj", weights["w13"][sl]), ("down_proj", weights["w2"][sl]),
                    ("gate_up_proj_weight_scale", weights["w13_sf"][sl]), ("down_proj_weight_scale", weights["w2_sf"][sl]),
                    ("gate_up_proj_weight_scale_2", torch.stack((gs, gs), 1)), ("down_proj_weight_scale_2", weights["w2_gs"][sl].float())):
        ex.register_parameter(name, nn.Parameter(t.clone().contiguous(), requires_grad=False))
    norm = MuseSpark1xRMSNormWithInputScale(H, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                           post_norm_gain_center_type="one")
    norm.weight.data = weights["post_norm_w"].float().to(weights["w13"].device)
    norm.precompute_effective_weight()
    object.__setattr__(ex, "post_expert_norm", norm)
    moe = MuseSpark1xMoE.__new__(MuseSpark1xMoE)
    nn.Module.__init__(moe)
    moe.nvfp4_checkpoint, moe.layer_idx, moe.moe_tp_size, moe.experts = True, layer_idx, 1, ex
    return moe


def prepare(weights):
    from torch import nn
    t0 = time.time()
    model = nn.Module()
    model.layers = nn.ModuleList([_fake_moe(weights, 0, 3), _fake_moe(weights, 32, 4)])
    state = {"ok": False}
    try:
        setup_model(model)
        ex = model.layers[0].experts
        state["ok"] = owns(ex) and owns(model.layers[1].experts)
        _log(f"KH2 owns {owns(ex)} {owns(model.layers[1].experts)} param shapes "
             f"{[tuple(p.shape) for p in ex.parameters()]} "
             f"views={owns(ex) and ex.gate_up_proj.data_ptr() == _RUNTIME.packed[ex].w13.data_ptr()}")
    except Exception:  # noqa: BLE001
        import traceback
        _log("KH2 FAILED: " + traceback.format_exc()[-3000:])
    state["model"] = model
    if not state["ok"]:
        state["nat"] = Natives(weights["w13"][:32], weights["w13_sf"][:32],
                               torch.stack((weights["w13_gs"][:32].float(),) * 2, 1), weights["w2"][:32],
                               weights["w2_sf"][:32], weights["w2_gs"][:32].float(),
                               (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16), 1e-8, 0)
        state["bank"] = marlin_bank(state["nat"])
    torch.cuda.synchronize()
    _log(f"KH2 prepare total {time.time() - t0:.1f}s ok={state['ok']}")
    return state


def kernel_fn(data, state):
    x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    if state["ok"]:
        ex = state["model"].layers[0].experts
        return experts_forward(ex, x, tw, ids, ex.post_expert_norm, None)
    return marlin_forward(state["bank"], state["nat"], x, ids.to(torch.int32), tw.to(torch.float32))
'''

head = "# okc: problem=muse_moe_w4a16\n"
out = head + '"""KH1: H1 serving core (moe v9 inside SGLang v0.5.23) validated on the kernel track. Generated by make_kcheck.py."""\n'
out += kern.split('"""', 2)[2] + "\n" + SHIM + core.split('"""', 2)[2] + (ADAPTOR_GLUE if GLUE else ADAPTOR)
name = "kcheck_h1_glue.py" if GLUE else "kcheck_h1.py"
open(os.path.join(ROOT, "serving/h1", name), "w").write(out)
print("wrote serving/h1/" + name, len(out), "bytes")
