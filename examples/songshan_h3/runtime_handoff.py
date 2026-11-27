"""Package or run the tested gfx936 FL2VA userspace on a compatible Hygon image."""

import argparse
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import runpy
import stat
import subprocess
import sys
import sysconfig
import tarfile
from datetime import datetime
from uuid import uuid4


CHECKOUT = "h3_cpu_check.5etxQ0"
PACKAGE = "h3-runtime"
CORE = "InfiniCore-omp"
LM = "InfiniLM-offline"
LAUNCHER = f"{LM}/examples/songshan_h3/run_fl2va.py"
DTK = Path("/opt/dtk")
RUNTIME_DIRS = (
    "runtime/torchvision_h3_20261101_024134_da8f58",
    "runtime/h3_v1_20261101_021656_303076",
    "tools/triton351_cp311",
    "runtime/python_20261030_045651_0257ab",
    "tools/ninetoothed_site",
    "tools/ntops/src",
)
EXCLUDE = {".git", ".xmake", "__pycache__", ".pytest_cache"}
OFFICIAL_FL2VA_SPEC = {
    "width": 768,
    "height": 928,
    "steps": 50,
    "num_frames": 124,
    "seed": 42,
    "fps": 24,
}
OFFICIAL_ENTRY_SHA256 = "d744878f26759bc090a3e2ed2650f9f503dc717efafe50ddf4336b93f179f69d"
OFFICIAL_FIRST_FRAME_SHA256 = "1e71abf29876f248088a11211a350ed3d26a0c68aa34f6e45738771eb2d45a22"
OFFICIAL_ENTRY_COMMIT = "65deb91f840ebaef752d028fad2f3217ce0950f4"
OFFICIAL_PROMPT = "A dog falls asleep"
OFFICIAL_GPUS = "0,1,2,3,4,5,6,7"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def official_entry_sha256(path):
    # Git may check out the unchanged official script with CRLF on Windows.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_official_inputs(root):
    entry = root / LM / "examples/minimax_h3.py"
    entry_hash = official_entry_sha256(entry)
    if entry_hash != OFFICIAL_ENTRY_SHA256:
        raise ValueError(f"Official minimax_h3.py SHA256 mismatch: {entry_hash}; expected {OFFICIAL_ENTRY_SHA256}")
    image = root / "Golde33443.jpg"
    image_hash = sha256(image)
    if image_hash != OFFICIAL_FIRST_FRAME_SHA256:
        raise ValueError(f"Official first-frame SHA256 mismatch: {image_hash}; expected {OFFICIAL_FIRST_FRAME_SHA256}")
    return entry_hash, image_hash


def validate_official_command(command):
    if not isinstance(command, list) or not all(isinstance(value, str) for value in command):
        raise ValueError("Official command must be an argument list")
    if command.count("--") != 1:
        raise ValueError("Official command requires one FL2VA argument separator")
    prefix = command[:command.index("--")]
    if len(prefix) != 7 or prefix[1] != "-u" or prefix[3] != "--build-dir" or prefix[5] != "--profile-json":
        raise ValueError("Unexpected official FL2VA launcher arguments")
    build = Path(prefix[4])
    root = build.parent
    if build.name != "build" or Path(prefix[2]).resolve() != (root / LAUNCHER).resolve():
        raise ValueError("Official command must use the runtime's optimized FL2VA launcher")
    forwarded = command[command.index("--") + 1:]
    if len(forwarded) % 2:
        raise ValueError("Malformed official FL2VA arguments")
    options = {}
    for key, value in zip(forwarded[::2], forwarded[1::2]):
        if key in options:
            raise ValueError(f"Duplicate official FL2VA argument: {key}")
        options[key] = value
    expected = {
        "--text": OFFICIAL_PROMPT,
        "--gpus": OFFICIAL_GPUS,
        **{f"--{key.replace('_', '-')}": str(OFFICIAL_FL2VA_SPEC[key])
           for key in ("width", "height", "num_frames", "steps", "seed")},
    }
    paths = {"--model-path", "--first-frame", "--output"}
    if set(options) != set(expected) | paths:
        raise ValueError(f"Unexpected official FL2VA argument set: {sorted(options)}")
    for key, value in expected.items():
        if options[key] != value:
            raise ValueError(f"Official FL2VA argument mismatch: {key}={options[key]!r}; expected {value!r}")
    if any(not options[key] for key in paths):
        raise ValueError("Official FL2VA input/output paths must not be empty")
    if Path(options["--first-frame"]).resolve() != (root / "Golde33443.jpg").resolve():
        raise ValueError("Official command must use the verified runtime first frame")
    if Path(prefix[6]).resolve() != (Path(options["--output"]).parent / "profile.json").resolve():
        raise ValueError("Official command must save its profile beside its output")
    return options


def build_official_command(root, model, run):
    spec = OFFICIAL_FL2VA_SPEC
    command = [
        sys.executable, "-u", str(root / LAUNCHER),
        "--build-dir", str(root / "build"), "--profile-json", str(run / "profile.json"),
        "--", "--model-path", str(model), "--first-frame", str(root / "Golde33443.jpg"),
        "--text", OFFICIAL_PROMPT, "--gpus", OFFICIAL_GPUS,
        "--width", str(spec["width"]), "--height", str(spec["height"]),
        "--num-frames", str(spec["num_frames"]), "--steps", str(spec["steps"]),
        "--seed", str(spec["seed"]), "--output", str(run / "dog_falls_asleep.mp4"),
    ]
    validate_official_command(command)
    return command


def validate_run_spec(record):
    if not isinstance(record, dict) or record.get("spec") != OFFICIAL_FL2VA_SPEC:
        raise ValueError("Recorded FL2VA specification does not match the official specification")
    if record.get("official_entry_sha256") != OFFICIAL_ENTRY_SHA256:
        raise ValueError("Recorded official source SHA256 mismatch")
    if record.get("first_frame_sha256") != OFFICIAL_FIRST_FRAME_SHA256:
        raise ValueError("Recorded official first-frame SHA256 mismatch")
    return validate_official_command(record.get("argv"))


def environment_info():
    import torch

    return {
        "python": list(sys.version_info[:3]),
        "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "machine": platform.machine(),
        "libc": list(platform.libc_ver()),
        "torch": str(torch.__version__),
        "torch_distribution": metadata.version("torch"),
        "hip": torch.version.hip,
        "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
    }


def add_tree(archive, source, relative, boundary=None):
    if source.name in EXCLUDE or source.suffix in {".pyc", ".pyo"}:
        return
    resolved = source.resolve(strict=True)
    if boundary is None:
        boundary = resolved
    if not resolved.is_relative_to(boundary):
        raise ValueError(f"Symlink outside selected directory: {source} -> {resolved}")
    mode = source.stat().st_mode
    if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
        raise ValueError(f"Unexpected file type: {source}")
    entry = archive.gettarinfo(str(source), arcname=f"{PACKAGE}/{relative}")
    entry.uid = entry.gid = 0
    entry.uname = entry.gname = ""
    if entry.isfile():
        with source.open("rb") as stream:
            archive.addfile(entry, stream)
    else:
        archive.addfile(entry)
    if stat.S_ISDIR(mode):
        for child in sorted(source.iterdir()):
            add_tree(archive, child, f"{relative}/{child.name}", boundary)


def add_json(archive, relative, value):
    data = (json.dumps(value, indent=2) + "\n").encode()
    item = tarfile.TarInfo(f"{PACKAGE}/{relative}")
    item.mode = 0o644
    item.size = len(data)
    archive.addfile(item, io.BytesIO(data))


def unpack(archive, destination):
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    expected = checksum.read_text(encoding="utf-8").split()[0]
    if sha256(archive) != expected:
        raise ValueError(f"Archive checksum mismatch: {archive}")
    root = destination / PACKAGE
    if root.exists() or root.is_symlink():
        raise ValueError(f"Choose a destination without an existing {PACKAGE} directory")
    destination.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    with tarfile.open(archive, "r:gz") as bundle:
        for item in bundle:
            parts = Path(item.name).parts
            if not parts or parts[0] != PACKAGE or ".." in parts or not (item.isfile() or item.isdir()):
                raise ValueError(f"Unexpected archive entry: {item.name}")
            if item.isdir():
                (destination / item.name).mkdir(parents=True, exist_ok=True)
                continue
            output = destination / item.name
            output.parent.mkdir(parents=True, exist_ok=True)
            mode = 0o770 if item.mode & 0o111 else 0o660
            with bundle.extractfile(item) as source, open(
                output, "xb", opener=lambda path, flags: os.open(path, flags, mode)
            ) as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
    print(f"H3_RUNTIME_UNPACKED: {destination / PACKAGE}")


def pack(afs):
    project = afs / CHECKOUT
    build = (project / "build").resolve(strict=True)
    launcher = project / LAUNCHER
    read_manifest = runpy.run_path(str(launcher))["read_build_manifest"]
    sources, libraries = read_manifest(build)
    for key, name in (("core_dir", CORE), ("lm_dir", LM)):
        if sources[key] != (project / name).resolve(strict=True):
            raise ValueError(f"Unexpected source directory for {key}: {sources[key]}")
    manifest = json.loads((build / "manifest.json").read_text())
    manifest.update(core_dir=f"../{CORE}", lm_dir=f"../{LM}", dtk_root=str(DTK))

    report = environment_info()
    if report["python"][:2] != [3, 11] or report["machine"] != "x86_64":
        raise ValueError(f"Expected Linux x86_64 Python 3.11: {report}")
    if report["torch"].split("+")[0] != "2.9.0" or not report["hip"] or report["cxx11_abi"] != 1:
        raise ValueError(f"Expected Hygon PyTorch 2.9.0, HIP and C++11 ABI=1: {report}")

    stage = afs / "songshan_stage1"
    files = {
        name: project / name for name in (
            f"{CORE}/python", f"{LM}/python", LAUNCHER,
            f"{LM}/examples/minimax_h3.py", "build/install/lib",
        )
    }
    for relative in RUNTIME_DIRS:
        files[f"deps/{relative}"] = stage / relative
    files["Golde33443.jpg"] = afs / "测试/Golde33443.jpg"
    files["h3_runtime_handoff.py"] = Path(__file__).resolve()
    for name, path in libraries.items():
        if name != "mha":
            files[f"build/{path.relative_to(build).as_posix()}"] = path
    for path in files.values():
        path.resolve(strict=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = afs / f"h3-runtime-{stamp}.tar.gz"
    with tarfile.open(output, "x:gz", dereference=True, compresslevel=3) as archive:
        add_json(archive, "build/manifest.json", manifest)
        add_json(archive, "runtime-fingerprint.json", report)
        for relative, path in files.items():
            print(f"PACK: {relative}", flush=True)
            add_tree(archive, path, relative)
    with output.with_suffix(output.suffix + ".sha256").open("x", encoding="utf-8") as checksum:
        checksum.write(f"{sha256(output)}  {output.name}\n")
    print(f"H3_RUNTIME_PACKAGE_READY: {output}", flush=True)


def joined(paths):
    return os.pathsep.join(map(str, paths))


def runtime_env(root):
    build = root / "build"
    core_python = root / CORE / "python"
    lm_python = root / LM / "python"
    deps = [root / "deps" / name for name in RUNTIME_DIRS]
    for directory in deps:
        if not directory.is_dir():
            raise ValueError(f"Missing runtime dependency directory: {directory}")
    python_paths = [core_python, lm_python, *deps]
    support = root / "deps/support_v1"
    if support.is_dir():
        python_paths.insert(0, support)
    return {
        **os.environ,
        "INFINI_ROOT": str(build / "install"),
        "PYTHONPATH": joined(python_paths),
        "LD_LIBRARY_PATH": joined([
            build / "install/lib", DTK / "lib", DTK / "cuda/cuda/lib64",
            *filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)),
        ]),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }


def preflight(root, env, gpu):
    build = root / "build"
    launcher = root / LAUNCHER
    saved = json.loads((root / "runtime-fingerprint.json").read_text())
    sources, libraries = runpy.run_path(str(launcher))["read_build_manifest"](build)
    command = [sys.executable, str(Path(__file__).resolve()), "_probe"]
    if gpu:
        command.append("--gpu")
    actual = json.loads(subprocess.check_output(command, env=env, text=True).splitlines()[-1])
    for key in ("machine", "ext_suffix", "torch", "torch_distribution", "hip", "cxx11_abi"):
        if saved[key] != actual[key]:
            raise ValueError(f"{key} mismatch: packaged {saved[key]!r}; target {actual[key]!r}")
    if saved["python"][:2] != actual["python"][:2]:
        raise ValueError(f"Python version mismatch: {actual['python']}")
    torch_lib = str(Path(actual["torch_file"]).parent / "lib")
    env["LD_LIBRARY_PATH"] += os.pathsep + torch_lib
    native = list(libraries.values())
    native.extend(sorted((build / "install/lib").glob("libinfini*.so")))
    for package, key in (("infinicore", "core_dir"), ("infinilm", "lm_dir")):
        native.append(
            sources[key] / "python" / package / "lib" / f"_{package}{actual['ext_suffix']}"
        )
    for library in native:
        result = subprocess.run(["ldd", str(library)], env=env, capture_output=True, text=True)
        output = result.stdout + result.stderr
        if result.returncode != 0 or "not found" in output:
            raise ValueError(f"Unable to resolve dependencies for {library.name}\n{output}")
    print("H3_RUNTIME_CHECK_PASS", json.dumps(actual), flush=True)
    return libraries


def probe(gpu):
    import torch

    info = environment_info()
    info["torch_file"] = torch.__file__
    if gpu:
        count = torch.cuda.device_count()
        devices = [torch.cuda.get_device_properties(index) for index in range(min(count, 8))]
        architectures = [device.gcnArchName.split(":", 1)[0] for device in devices]
        if count < 8 or architectures != ["gfx936"] * 8:
            raise ValueError(f"Need 8 visible gfx936 DCUs, found {count}: {architectures}")
        info["devices"] = architectures
    print(json.dumps(info))


def run_video(root, args):
    model = args.model.resolve(strict=True)
    if not (model / "model_index.json").is_file():
        raise ValueError(f"MiniMax-H3 diffusers model missing: {model}")
    entry_hash, image_hash = verify_official_inputs(root)
    env = runtime_env(root)
    libraries = preflight(root, env, gpu=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = output / f"fl2va-{stamp}-{uuid4().hex[:8]}"
    run.mkdir(mode=0o770)
    video = run / "dog_falls_asleep.mp4"
    print(f"RUN_DIRECTORY: {run}", flush=True)
    command = build_official_command(root, model, run)
    record = {
        "spec": dict(OFFICIAL_FL2VA_SPEC),
        "argv": command,
        "official_entry_sha256": entry_hash,
        "official_entry_commit": OFFICIAL_ENTRY_COMMIT,
        "official_entry_sha256_normalization": "LF",
        "first_frame_sha256": image_hash,
        "aot_hashes": {name: sha256(path) for name, path in libraries.items()},
    }
    validate_run_spec(record)
    (run / "run_spec.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (run / "run.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if child.wait():
                raise ValueError(f"FL2VA exited {child.returncode}. See {run / 'run.log'}")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "_video", str(video)], env=env, check=True)


def video_check(video):
    import av

    video = Path(video)
    recorded_spec = video.parent / "run_spec.json"
    if not recorded_spec.is_file():
        raise ValueError("Missing run_spec.json: video metadata cannot verify generation steps or seed")
    options = validate_run_spec(json.loads(recorded_spec.read_text(encoding="utf-8")))
    if Path(options["--output"]).resolve() != video.resolve():
        raise ValueError("Recorded output path does not match the video under validation")
    with av.open(str(video)) as container:
        if not container.streams.video or not container.streams.audio:
            raise ValueError("Missing video or audio stream")
        stream = container.streams.video[0]
        fps = stream.average_rate
        sizes = set()
        count = 0
        for frame in container.decode(stream):
            sizes.add((frame.width, frame.height))
            count += 1
    spec = OFFICIAL_FL2VA_SPEC
    if sizes != {(spec["width"], spec["height"])} or count != spec["num_frames"] or fps != spec["fps"]:
        raise ValueError(f"Unexpected video: {sizes}, {count} frames, {fps} fps")
    print(f"H3_FL2VA_VIDEO_PASS: {video} | {spec['width']}x{spec['height']} | {count} frames | {fps} FPS | audio")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    pack_args = sub.add_parser("pack")
    pack_args.add_argument("--afs", type=Path, required=True)
    unpack_args = sub.add_parser("unpack")
    unpack_args.add_argument("archive", type=Path)
    unpack_args.add_argument("destination", type=Path)
    sub.add_parser("check")
    run_args = sub.add_parser("run")
    run_args.add_argument("--model", type=Path, required=True)
    run_args.add_argument("--output-dir", type=Path, default=Path.cwd() / "h3-results")
    probe_args = sub.add_parser("_probe")
    probe_args.add_argument("--gpu", action="store_true")
    video_args = sub.add_parser("_video")
    video_args.add_argument("video", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.mode == "pack":
        pack(args.afs.resolve(strict=True))
    elif args.mode == "unpack":
        os.umask(0o007)
        unpack(args.archive.resolve(strict=True), args.destination.resolve())
    elif args.mode == "check":
        preflight(root, runtime_env(root), gpu=False)
    elif args.mode == "run":
        os.umask(0o007)
        run_video(root, args)
    elif args.mode == "_probe":
        probe(args.gpu)
    elif args.mode == "_video":
        video_check(args.video)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
