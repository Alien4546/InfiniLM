"""Run InfiniLM FL2VA with the gfx936 NineToothed libraries from a local build."""

import argparse
import ast
import contextvars
import ctypes
from datetime import datetime, timezone
import functools
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import sysconfig
from time import perf_counter


_REEXEC_DIR = "_SONGSHAN_H3_REEXEC_DIR"
_AOT_LIBRARY_KEYS = ("d72", "d128", "d64", "cast", "mha")
_OFFICIAL_ENTRY_SHA256 = "d744878f26759bc090a3e2ed2650f9f503dc717efafe50ddf4336b93f179f69d"
_OFFICIAL_ENTRY_COMMIT = "65deb91f840ebaef752d028fad2f3217ce0950f4"
_OFFICIAL_GENERATION_SPEC = {
    "width": 768,
    "height": 928,
    "steps": 50,
    "num_frames": 124,
    "seed": 42,
}


def official_argument_parser(entry):
    """Read only the unchanged entry's argument definitions, without model imports."""
    source = entry.read_text(encoding="utf-8")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest != _OFFICIAL_ENTRY_SHA256:
        raise ValueError(f"Official entry SHA256 mismatch (normalized LF): {entry}")
    tree = ast.parse(source, filename=str(entry))
    functions = {
        node.name: node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("add_common_arguments", "parse_args")
    }
    if set(functions) != {"add_common_arguments", "parse_args"}:
        raise ValueError("Official entry must define its original argument parser")
    parse_function = functions["parse_args"]
    final = parse_function.body[-1]
    if not (
        isinstance(final, ast.Return)
        and isinstance(final.value, ast.Call)
        and isinstance(final.value.func, ast.Attribute)
        and isinstance(final.value.func.value, ast.Name)
        and final.value.func.value.id == "parser"
        and final.value.func.attr == "parse_args"
        and not final.value.args and not final.value.keywords
    ):
        raise ValueError("Unexpected official argument parser structure")
    # Return the real parser instead of reading process argv. No source file is changed.
    final.value = ast.Name(id="parser", ctx=ast.Load())
    module = ast.Module(body=[functions["add_common_arguments"], parse_function], type_ignores=[])
    namespace = {"argparse": argparse}
    exec(compile(ast.fix_missing_locations(module), str(entry), "exec"), namespace)
    parser = namespace["parse_args"]()

    def disable_abbreviations(current):
        current.allow_abbrev = False
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                for child in action.choices.values():
                    disable_abbreviations(child)

    disable_abbreviations(parser)
    return parser, digest


def enforce_official_generation(entry, forwarded):
    """Resolve the official CLI and return explicit arguments plus a CPU-only audit."""
    entry = Path(entry).resolve()
    parser, source_hash = official_argument_parser(entry)
    submitted = list(forwarded)
    profile_flags = {f"--{name.replace('_', '-')}" for name in _OFFICIAL_GENERATION_SPEC}
    present = set()
    for token in submitted:
        option = token.split("=", 1)[0]
        if option in profile_flags:
            if option in present:
                raise ValueError(f"Duplicate official generation option: {option}")
            present.add(option)
    resolved = parser.parse_args(["fl2va", *submitted])
    for name, expected in _OFFICIAL_GENERATION_SPEC.items():
        actual = getattr(resolved, name)
        if actual is not None and actual != expected:
            raise ValueError(
                f"Official FL2VA requires --{name.replace('_', '-')} {expected}; received {actual}"
            )
    # Add only missing defaults, preserving each accepted option exactly once.
    explicit = list(submitted)
    for name, value in _OFFICIAL_GENERATION_SPEC.items():
        option = f"--{name.replace('_', '-')}"
        if option not in present:
            explicit.extend((option, str(value)))
    resolved = parser.parse_args(["fl2va", *explicit])
    if any(getattr(resolved, name) != value for name, value in _OFFICIAL_GENERATION_SPEC.items()):
        raise ValueError("Resolved official FL2VA generation specification is inconsistent")
    return explicit, {
        "schema_version": 1,
        "official_generation_spec": dict(_OFFICIAL_GENERATION_SPEC),
        "resolved_args": vars(resolved),
        "submitted_argv": [str(entry), "fl2va", *submitted],
        "actual_argv": [str(entry), "fl2va", *explicit],
        "official_entry": {
            "path": str(entry),
            "sha256_normalized_lf": source_hash,
            "upstream_commit": _OFFICIAL_ENTRY_COMMIT,
        },
        "quality_validation": "not_performed",
    }


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_run_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty build artifact: {path}")


def read_build_manifest(build_dir):
    manifest_path = build_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("target") != "gfx936":
        raise ValueError(f"{manifest_path} must describe a gfx936 build")

    source_dirs = {}
    for key in ("core_dir", "lm_dir", "dtk_root"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing {key} in {manifest_path}")
        path = (build_dir / value).resolve()
        if not path.is_dir():
            raise ValueError(f"Directory for {key} not found: {path}")
        source_dirs[key] = path

    lm_dir = source_dirs["lm_dir"]
    if lm_dir != Path(__file__).resolve().parents[2]:
        raise ValueError(f"Run the FL2VA entry from the InfiniLM checkout built at {lm_dir}")
    require_file(lm_dir / "examples/minimax_h3.py")

    lib_dir = build_dir / "install/lib"
    for name in ("infinicore_cpp_api", "infiniop", "infinirt", "infiniccl"):
        require_file(lib_dir / f"lib{name}.so")
    extension_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for package, source_key in (("infinicore", "core_dir"), ("infinilm", "lm_dir")):
        require_file(source_dirs[source_key] / "python" / package / "lib" / f"_{package}{extension_suffix}")

    records = manifest.get("libraries")
    if not isinstance(records, dict):
        raise ValueError(f"Missing libraries in {manifest_path}")
    libraries = {}
    for key in _AOT_LIBRARY_KEYS:
        record = records.get(key)
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"Missing library entry {key} in {manifest_path}")
        relative_path = Path(record["path"])
        path = (build_dir / relative_path).resolve()
        if relative_path.is_absolute() or not path.is_relative_to(build_dir):
            raise ValueError(f"Library {key} must be inside {build_dir}")
        require_file(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record.get("sha256"):
            raise ValueError(f"SHA256 mismatch for {key}: {path}")
        libraries[key] = path

    return source_dirs, libraries


def launch_with_library_paths(build_dir, source_dirs, libraries):
    env = os.environ.copy()
    install = build_dir / "install"
    dtk = source_dirs["dtk_root"]
    paths = {
        "LD_LIBRARY_PATH": (install / "lib", dtk / "lib", dtk / "cuda/cuda/lib64"),
        "PYTHONPATH": (source_dirs["core_dir"] / "python", source_dirs["lm_dir"] / "python"),
    }
    for name, prepend in paths.items():
        entries = [str(path) for path in prepend]
        if env.get(name):
            entries.append(env[name])
        env[name] = os.pathsep.join(entries)
    env.update(
        INFINI_ROOT=str(install),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        SONGSHAN_NT_CAST_LIBRARY=str(libraries["cast"]),
        SONGSHAN_NT_MHA_D72_LIBRARY=str(libraries["d72"]),
        SONGSHAN_NT_MHA_D128_LIBRARY=str(libraries["d128"]),
    )
    env[_REEXEC_DIR] = str(build_dir)
    env.pop("H3_STAGE_TRACE_DIR", None)
    # The native loader reads LD_LIBRARY_PATH at process startup.
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env)


class TensorArg(ctypes.Structure):
    # Matches NineToothedTensor in the generated ninetoothed.h.
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.POINTER(ctypes.c_uint64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
    ]

    @classmethod
    def tensor(cls, tensor):
        shape = (ctypes.c_uint64 * tensor.ndim)(*tensor.shape)
        strides = (ctypes.c_int64 * tensor.ndim)(*tensor.stride())
        arg = cls(tensor.data_ptr(), shape, strides)
        arg._keep = (tensor, shape, strides)
        return arg

    @classmethod
    def scalar(cls, value, kind):
        cell = kind(value)
        arg = cls(ctypes.addressof(cell), None, None)
        arg._keep = cell
        return arg


def install_vae_attention(torch, vae_module, path):
    library = ctypes.CDLL(str(path))
    launch = getattr(library, "launch_" + Path(path).stem)
    launch.restype = ctypes.c_int
    launch.argtypes = [ctypes.c_void_p] + [TensorArg] * 9
    first_call = True

    def nt_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                     is_causal=False, scale=None, enable_gqa=False,
                     backend=None, parallel_config=None, **kwargs):
        nonlocal first_call
        if attn_mask is not None or dropout_p or is_causal or enable_gqa or parallel_config is not None or kwargs:
            raise RuntimeError("NineToothed VAE attention requires unmasked noncausal self-attention")
        if not (query.shape == key.shape == value.shape and query.ndim == 4
                and query.shape[0] == 1 and query.shape[2:] == (32, 64)):
            raise RuntimeError(f"Unsupported VAE attention shapes: {query.shape}, {key.shape}, {value.shape}")
        for tensor in (query, key, value):
            if tensor.dtype != torch.bfloat16 or not tensor.is_cuda or tensor.device != query.device:
                raise RuntimeError(f"Unsupported VAE attention dtype/device: {tensor.dtype}, {tensor.device}")
            if tensor.stride(-1) != 1 or any(s <= 0 for s in tensor.stride()) or tensor.data_ptr() % 16:
                raise RuntimeError(f"Unsupported VAE attention strides/alignment: {tensor.stride()}")

        with torch.cuda.device(query.device):
            output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
            tensors = [tensor.transpose(1, 2) for tensor in (query, key, value)]
            # The unmasked kernel takes a valid descriptor for the unused mask.
            args = [TensorArg.tensor(tensor) for tensor in (*tensors, tensors[0])]
            args += [
                TensorArg.scalar(0, ctypes.c_int64),
                TensorArg.scalar(64 ** -0.5 if scale is None else scale, ctypes.c_double),
                TensorArg.tensor(output.transpose(1, 2)),
                TensorArg.scalar(0, ctypes.c_int64),
                TensorArg.scalar(1, ctypes.c_int64),
            ]
            stream = torch.cuda.current_stream(query.device)
            status = launch(ctypes.c_void_p(stream.cuda_stream), *args)
            if status:
                raise RuntimeError(f"NineToothed VAE attention launch failed: {status}")
        if first_call:
            print("VAE_NT_ATTENTION_FIRST_CALL:", tuple(query.shape), query.dtype, flush=True)
            first_call = False
        return output

    vae_module.dispatch_attention_fn = nt_attention
    print("VAE_NT_ADAPTER_ENABLED:", path, flush=True)


def install_h3_synchronization(torch, engine, runner, profile_enabled):
    active_step = contextvars.ContextVar("songshan_h3_step", default=None)
    steps = []
    original_call = runner.__call__
    original_input = runner._to_infinicore
    original_forward = engine.forward_raw

    def timed(function, key):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            row = active_step.get()
            if row is None or not profile_enabled:
                return function(*args, **kwargs)
            start = perf_counter()
            result = function(*args, **kwargs)
            row[key] = row.get(key, 0.0) + perf_counter() - start
            return result

        return wrapped

    wait = timed(torch.cuda.synchronize, "producer_wait_s")
    convert_input = timed(original_input, "input_wrap_s")
    submit_forward = timed(original_forward, "native_forward_host_s")

    @functools.wraps(original_input)
    def synchronized_input(tensor):
        if tensor.is_cuda:
            wait(tensor.device)
        return convert_input(tensor)

    @functools.wraps(original_call)
    def synchronized_call(self, *args, **kwargs):
        row = {"step": len(steps) + 1}
        token = active_step.set(row)
        start = perf_counter()
        try:
            result = original_call(self, *args, **kwargs)
            if profile_enabled:
                row["runner_wall_s"] = perf_counter() - start
                steps.append(row)
                print("H3_PROFILE_STEP", json.dumps(row), flush=True)
            return result
        finally:
            active_step.reset(token)

    @functools.wraps(original_forward)
    def forward_with_completion(self, *args, **kwargs):
        output = submit_forward(self, *args, **kwargs)
        row = active_step.get()
        if row is not None:
            start = perf_counter()
            # Complete native work while the caller still holds the inputs.
            for device in self.distributed_config.tp_device_ids:
                torch.cuda.synchronize(device)
            if profile_enabled:
                row["tp8_completion_wait_s"] = perf_counter() - start
        return output

    runner._to_infinicore = staticmethod(synchronized_input)
    runner._to_torch = staticmethod(timed(runner._to_torch, "output_bridge_s"))
    runner.__call__ = synchronized_call
    engine.forward_raw = forward_with_completion
    return steps


def generate(entry, forwarded, libraries, profile_path, run_spec):
    import torch
    from diffusers.models.autoencoders import autoencoder_kl_minimax_h3
    from infinilm.infer_engine import InferEngine
    from infinilm.multimodal.minimax_h3 import MiniMaxH3TransformerRunner

    steps = install_h3_synchronization(torch, InferEngine, MiniMaxH3TransformerRunner, profile_path is not None)
    run_spec["steps"] = steps
    install_vae_attention(torch, autoencoder_kl_minimax_h3, libraries["d64"])

    registrar = ctypes.CDLL(str(libraries["mha"]), mode=ctypes.RTLD_GLOBAL)
    register = registrar.songshan_register_nt_mha_backend
    register.argtypes = []
    register.restype = ctypes.c_int
    error = registrar.songshan_nt_mha_last_error
    error.argtypes = []
    error.restype = ctypes.c_char_p
    if register():
        raise RuntimeError((error() or b"NineToothed MHA registration failed").decode("utf-8", errors="replace"))
    print("NT_MHA_BACKEND_REGISTERED:", libraries["mha"], flush=True)

    if profile_path is not None:
        profile_path.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(entry), "fl2va", *forwarded]
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        if profile_path is not None:
            write_run_record(profile_path, run_spec)


def main():
    parser = argparse.ArgumentParser(
        description="Run InfiniLM FL2VA using the locally built gfx936 NineToothed backend.",
        epilog=(
            "FL2VA options are forwarded to examples/minimax_h3.py fl2va, including "
            "--model-path, --first-frame, --text, --output, --gpus, --width, --height, "
            "--num-frames, --steps and --seed. Official generation is fixed at width 768, "
            "height 928, 50 steps, 124 frames and seed 42. Put -- before FL2VA options "
            "to forward its -h or --help."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--build-dir", type=Path, help="Directory containing the build manifest; required for generation")
    parser.add_argument("--profile-json", type=Path, help="Save the run specification and per-step timing to this file")
    parser.add_argument("--run-spec-json", type=Path, help="Run audit file; defaults to <output>.run-spec.json")
    parser.add_argument("--validate-only", action="store_true", help="Check official arguments on CPU without model, build or GPU loading")
    args, forwarded = parser.parse_known_args()
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    entry = Path(__file__).resolve().parents[2] / "examples/minimax_h3.py"
    try:
        forwarded, run_spec = enforce_official_generation(entry, forwarded)
    except (OSError, ValueError, SyntaxError) as error:
        parser.error(str(error))
    if args.validate_only:
        run_spec["generation_status"] = "not_started_validate_only"
        print("H3_OFFICIAL_ARGUMENTS_OK")
        print(json.dumps(run_spec, indent=2, ensure_ascii=False))
        if args.run_spec_json is not None:
            write_run_record(args.run_spec_json.resolve(), run_spec)
        return
    if args.build_dir is None:
        parser.error("--build-dir is required for generation")
    build_dir = args.build_dir.resolve()
    try:
        source_dirs, libraries = read_build_manifest(build_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if os.environ.pop(_REEXEC_DIR, None) != str(build_dir):
        launch_with_library_paths(build_dir, source_dirs, libraries)
    run_spec.update(
        started_at_utc=datetime.now(timezone.utc).isoformat(),
        process_id=os.getpid(),
        wrapper_argv=list(sys.argv),
        build_manifest={"path": str(build_dir / "manifest.json"), "sha256": file_sha256(build_dir / "manifest.json")},
        aot_libraries={key: {"path": str(path), "sha256": file_sha256(path)} for key, path in libraries.items()},
        input_images={},
        generation_status="running",
    )
    try:
        for name in ("first_frame", "last_frame"):
            value = run_spec["resolved_args"][name]
            if value is not None:
                path = Path(value).resolve()
                run_spec["input_images"][name] = {"path": str(path), "sha256": file_sha256(path)}
    except OSError as error:
        parser.error(str(error))
    output = Path(run_spec["resolved_args"]["output"])
    run_spec_path = (args.run_spec_json or Path(str(output) + ".run-spec.json")).resolve()
    profile_path = args.profile_json.resolve() if args.profile_json is not None else None
    write_run_record(run_spec_path, run_spec)
    print("H3_OFFICIAL_GENERATION_SPEC", json.dumps(run_spec["official_generation_spec"]), flush=True)
    try:
        generate(entry, forwarded, libraries, profile_path, run_spec)
    except BaseException as error:
        run_spec["generation_status"] = "failed"
        run_spec["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    else:
        run_spec["generation_status"] = "completed"
    finally:
        run_spec["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_run_record(run_spec_path, run_spec)
        if profile_path is not None:
            write_run_record(profile_path, run_spec)


if __name__ == "__main__":
    main()
