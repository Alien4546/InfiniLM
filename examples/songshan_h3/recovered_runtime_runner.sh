#!/usr/bin/env bash
set -eo pipefail
umask 007
: "${IFAB_AFS_HOME:?未设置 IFAB_AFS_HOME}"
H3_RUN_HOME="$IFAB_AFS_HOME/h3-finals-recovery"
mkdir -p "$H3_RUN_HOME/reports"
H3_RUN_FILE="$H3_RUN_HOME/run_h3_finals_recovered_v1.py"

cat > "$H3_RUN_FILE" <<'PY'
"""Validate the restored eight-card operators, then run the original video handoff."""

import ctypes
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4


ROOT = Path(os.environ["IFAB_AFS_HOME"]) / "h3-finals-recovery/h3-runtime"
DEPS = ("support_v1", "runtime/torchvision_h3_20261101_024134_da8f58",
        "runtime/h3_v1_20261101_021656_303076", "runtime/python_20261030_045651_0257ab")
OFFICIAL_SPEC = {"width": 768, "height": 928, "steps": 50,
                 "num_frames": 124, "seed": 42, "fps": 24}


def verified_handoff():
    path = ROOT / "h3_runtime_handoff.py"
    spec = importlib.util.spec_from_file_location("h3_original_handoff", path)
    handoff = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(handoff)
    if getattr(handoff, "OFFICIAL_FL2VA_SPEC", None) != OFFICIAL_SPEC:
        raise RuntimeError("Historical demo handoff detected. Apply the official-defaults overlay before running.")
    entry_hash, image_hash = handoff.verify_official_inputs(ROOT)
    command = handoff.build_official_command(ROOT, Path(os.environ.get(
        "H3_MODEL_DIR", "/public/home/aclsylqidf/shared/MiniMax-H3/diffusers")), ROOT.parent / "results/spec-validation")
    handoff.validate_official_command(command)
    helper = runpy.run_path(str(ROOT / "InfiniLM-offline/examples/songshan_h3/run_fl2va.py"))
    if "enforce_official_generation" not in helper:
        raise RuntimeError("The optimized launcher lacks the official-input guard. Apply the official-defaults overlay.")
    _, audit = helper["enforce_official_generation"](
        ROOT / "InfiniLM-offline/examples/minimax_h3.py", command[command.index("--") + 1:])
    print("OFFICIAL_INPUT_DEFAULTS_PASS " + json.dumps({"spec": OFFICIAL_SPEC,
          "official_entry_sha256": entry_hash, "first_frame_sha256": image_hash,
          "resolved_arguments": audit["resolved_args"]}), flush=True)
    return handoff


def smoke():
    sys.path[:0] = [str(ROOT / "InfiniCore-omp/python"), str(ROOT / "InfiniLM-offline/python")]
    sys.path[:0] = [str(ROOT / "deps" / name) for name in DEPS]
    import torch

    count = torch.cuda.device_count()
    architectures = [torch.cuda.get_device_properties(i).gcnArchName.split(":", 1)[0] for i in range(min(count, 8))]
    if count < 8 or architectures != ["gfx936"] * 8:
        raise RuntimeError(f"Need eight gfx936 devices; count={count}, arch={architectures}")
    helper = runpy.run_path(str(ROOT / "InfiniLM-offline/examples/songshan_h3/run_fl2va.py"))
    _, libraries = helper["read_build_manifest"]((ROOT / "build").resolve())
    os.environ.update(SONGSHAN_NT_CAST_LIBRARY=str(libraries["cast"]),
                      SONGSHAN_NT_MHA_D72_LIBRARY=str(libraries["d72"]),
                      SONGSHAN_NT_MHA_D128_LIBRARY=str(libraries["d128"]))
    import infinicore as core
    import infinilm

    print(f"GPU_NATIVE_IMPORT_PASS core={core.__file__} lm={infinilm.__file__}", flush=True)
    registrar = ctypes.CDLL(str(libraries["mha"]), mode=ctypes.RTLD_GLOBAL)
    register = registrar.songshan_register_nt_mha_backend
    register.argtypes, register.restype = [], ctypes.c_int
    error = registrar.songshan_nt_mha_last_error
    error.argtypes, error.restype = [], ctypes.c_char_p
    if register():
        raise RuntimeError((error() or b"MHA backend registration failed").decode(errors="replace"))
    adapter = SimpleNamespace()
    helper["install_vae_attention"](torch, adapter, libraries["d64"])
    rows = []
    for rank in range(8):
        torch.cuda.set_device(rank)
        core.set_device(core.device("cuda", rank))
        device = f"cuda:{rank}"
        source = torch.linspace(-3, 3, 257, device=device, dtype=torch.float32)
        middle = torch.empty_like(source, dtype=torch.bfloat16)
        restored = torch.empty_like(source)
        torch.cuda.synchronize(rank)
        core.cast(core.from_torch(source), out=core.from_torch(middle))
        core.sync_device()
        core.cast(core.from_torch(middle), out=core.from_torch(restored))
        core.sync_device()
        torch.cuda.synchronize(rank)
        if not torch.equal(middle, source.bfloat16()) or not torch.equal(restored, source.bfloat16().float()):
            raise RuntimeError(f"Cast mismatch on GPU {rank}")
        rows.append({"device": rank, "operation": "cast_both_directions", "passed": True})
        generator = torch.Generator(device=device).manual_seed(42 + rank)
        for dim, heads in ((72, 16), (128, 7), (64, 32)):
            q, k, v = [torch.randn((1, 63, heads, dim), device=device,
                                  dtype=torch.bfloat16, generator=generator) for _ in range(3)]
            torch.cuda.synchronize(rank)
            if dim == 64:
                output = adapter.dispatch_attention_fn(q, k, v)
            else:
                output = torch.empty_like(q)
                core.mha(*(core.from_torch(value) for value in (q, k, v)),
                         scale=dim ** -0.5, is_causal=False, out=core.from_torch(output))
                core.sync_device()
            torch.cuda.synchronize(rank)
            qh, kh, vh = [value.transpose(1, 2).float() for value in (q, k, v)]
            reference = (((qh @ kh.transpose(-2, -1)) * (dim ** -0.5)).softmax(-1) @ vh).transpose(1, 2)
            torch.testing.assert_close(output.float(), reference, atol=0.01, rtol=0.02, equal_nan=False)
            delta = output.float() - reference
            rows.append({"device": rank, "operation": f"attention_d{dim}", "passed": True,
                         "max_abs": delta.abs().max().item(), "mae": delta.abs().mean().item()})
        print(f"GPU_OPERATOR_PASS device={rank} cast+D72+D128+D64", flush=True)
    reports = ROOT.parent / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / f"gpu-smoke-{datetime.now():%Y%m%d_%H%M%S}-{uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"passed": True, "devices": architectures, "rows": rows,
                   "scope": "small operator checks; no full-model output-quality claim"}, stream, indent=2)
    print(f"GPU_SMOKE_REPORT: {path}", flush=True)
    print("H3_FINALS_EIGHT_GPU_SMOKE_PASS", flush=True)


def video():
    path = ROOT / "h3_runtime_handoff.py"
    handoff = verified_handoff()
    sys.argv = [str(path), "run", "--model", os.environ.get("H3_MODEL_DIR", "/public/home/aclsylqidf/shared/MiniMax-H3/diffusers"),
                "--output-dir", str(ROOT.parent / "results")]
    print("VIDEO_SPEC 768x928 frames=124 steps=50 seed=42 prompt=A dog falls asleep", flush=True)
    handoff.main()


if __name__ == "__main__":
    os.umask(0o007)
    if sys.argv[1:] == ["smoke"]:
        verified_handoff()
        smoke()
    elif sys.argv[1:] == ["--validate-only"]:
        verified_handoff()
    elif not sys.argv[1:]:
        verified_handoff()
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "smoke"], check=True)
        video()
    else:
        raise SystemExit("Use --validate-only for CPU input validation, smoke for operator checks, or no arguments for the official video")
PY

export INFINI_ROOT="$H3_RUN_HOME/h3-runtime/build/install"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python3 "$H3_RUN_FILE" --validate-only
H3_RUN_LOG="$H3_RUN_HOME/reports/official-video_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "正式规格：768x928，50 steps，124 frames，seed 42"
echo "完整日志：$H3_RUN_LOG"
python3 "$H3_RUN_FILE" 2>&1 | tee "$H3_RUN_LOG"
