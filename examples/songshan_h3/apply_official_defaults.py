"""Install the reviewed official FL2VA input overlay and validate it on CPU."""

import argparse
import ast
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import sys
import urllib.request
import zipfile
from uuid import uuid4


EXPECTED_OVERLAY_SHA256 = "51970c2430f9aabde78de5b670d10f12adc35df669ecb92230f96dd1e1bd33da"
OFFICIAL_ENTRY_SHA256 = "d744878f26759bc090a3e2ed2650f9f503dc717efafe50ddf4336b93f179f69d"
OFFICIAL_IMAGE_SHA256 = "1e71abf29876f248088a11211a350ed3d26a0c68aa34f6e45738771eb2d45a22"
OFFICIAL_SPEC = {"width": 768, "height": 928, "steps": 50, "num_frames": 124, "seed": 42, "fps": 24}
TARGETS = {
    "runtime/h3_runtime_handoff.py": ("runtime", "h3_runtime_handoff.py"),
    "runtime/InfiniLM-offline/examples/songshan_h3/run_fl2va.py": ("runtime", "InfiniLM-offline/examples/songshan_h3/run_fl2va.py"),
    "runtime/InfiniLM-offline/examples/minimax_h3.py": ("runtime", "InfiniLM-offline/examples/minimax_h3.py"),
    "runtime/official_input_spec.json": ("runtime", "official_input_spec.json"),
    "runtime/OFFICIAL_PROFILE_NOTICE.txt": ("runtime", "OFFICIAL_PROFILE_NOTICE.txt"),
    "recovery/run_h3_finals_recovered_v1.py": ("recovery", "run_h3_finals_recovered_v1.py"),
    "recovery/run_h3_finals_recovered_v1.sh": ("recovery", "run_h3_finals_recovered_v1.sh"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_hashes(root):
    build = (root / "build").resolve()
    manifest = json.loads((build / "manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for key in ("d72", "d128", "d64", "cast", "mha"):
        entry = manifest["libraries"][key]
        path = (build / entry["path"]).resolve()
        if not path.is_relative_to(build):
            raise ValueError(f"Unexpected native library path: {path}")
        actual = digest(path)
        if actual != entry["sha256"]:
            raise ValueError(f"Existing AOT library checksum mismatch: {key}")
        hashes[key] = actual
    return hashes


def cpu_validate(root):
    handoff = load_module(root / "h3_runtime_handoff.py", "h3_official_handoff_validation")
    if handoff.OFFICIAL_FL2VA_SPEC != OFFICIAL_SPEC:
        raise ValueError("Installed handoff has a different official profile")
    entry_hash, image_hash = handoff.verify_official_inputs(root)
    command = handoff.build_official_command(root, Path("/official-model-validation-only"), root.parent / "results/official-validation-only")
    handoff.validate_official_command(command)
    launcher = runpy.run_path(str(root / "InfiniLM-offline/examples/songshan_h3/run_fl2va.py"))
    entry = root / "InfiniLM-offline/examples/minimax_h3.py"
    forwarded = command[command.index("--") + 1:]
    explicit, audit = launcher["enforce_official_generation"](entry, forwarded)
    for key in ("width", "height", "steps", "num_frames", "seed"):
        if audit["resolved_args"][key] != OFFICIAL_SPEC[key]:
            raise ValueError(f"Official argument validation mismatch: {key}")
    rejected = []
    for flag, wrong in (("--width", "576"), ("--height", "384"), ("--steps", "10"),
                        ("--steps", "20"), ("--num-frames", "16"), ("--seed", "0")):
        invalid = list(forwarded)
        invalid[invalid.index(flag) + 1] = wrong
        try:
            launcher["enforce_official_generation"](entry, invalid)
        except ValueError:
            rejected.append(f"{flag}={wrong}")
        else:
            raise ValueError(f"Unsafe nonofficial argument was accepted: {flag}={wrong}")
    return {"official_spec": OFFICIAL_SPEC, "official_entry_sha256_lf": entry_hash,
            "official_first_frame_sha256": image_hash, "resolved_arguments": audit["resolved_args"],
            "actual_generation_arguments": explicit, "rejected_nonofficial_arguments": rejected,
            "gpu_started": False, "video_generated": False, "quality_validated": False}


def install(root, overlay, expected_sha256=None, source_ref=None):
    root = root.resolve(strict=True)
    if root.name != "h3-runtime":
        raise ValueError("Select the restored h3-runtime directory as --runtime-root")
    expected_sha256 = expected_sha256 or EXPECTED_OVERLAY_SHA256
    if digest(overlay) != expected_sha256:
        raise ValueError("Official overlay SHA256 mismatch")
    before = native_hashes(root)
    pending = []
    with zipfile.ZipFile(overlay) as bundle:
        manifest = json.loads(bundle.read("overlay_manifest.json"))
        records = manifest["files"]
        if set(records) != set(TARGETS) or manifest["official_spec"] != OFFICIAL_SPEC:
            raise ValueError("Unexpected overlay target files or profile")
        if set(bundle.namelist()) != {"overlay_manifest.json", *("payload/" + key for key in TARGETS)}:
            raise ValueError("Unexpected overlay archive members")
        for key, (base, relative) in TARGETS.items():
            data = bundle.read("payload/" + key)
            record = records[key]
            if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Overlay payload checksum mismatch: {key}")
            target = (root if base == "runtime" else root.parent) / relative
            boundary = root if base == "runtime" else root.parent
            if target.is_symlink() or not target.resolve().is_relative_to(boundary):
                raise ValueError(f"Unexpected destination path: {target}")
            if target.suffix == ".py":
                ast.parse(data.decode("utf-8"), filename=str(target))
            if key.endswith("/examples/minimax_h3.py") and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != OFFICIAL_ENTRY_SHA256:
                raise ValueError("Overlay does not contain the pinned official input script")
            if key.endswith("/Golde33443.jpg") and hashlib.sha256(data).hexdigest() != OFFICIAL_IMAGE_SHA256:
                raise ValueError("Overlay does not contain the official first frame")
            original = target.read_bytes() if target.is_file() else None
            if key.endswith("/examples/minimax_h3.py") and original is not None:
                if original.replace(b"\r\n", b"\n") == data:
                    # Preserve the official source bytes, including existing line endings.
                    data = original
            pending.append((key, target, data, original))
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}-{uuid4().hex[:8]}"
    backup = root.parent / "backups" / ("official-defaults-" + stamp)
    backup.mkdir(parents=True)
    for key, target, data, original in pending:
        if original is not None and original != data:
            path = backup / key
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(original)
    written = []
    try:
        for key, target, data, original in pending:
            if original == data:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("r+b" if original is not None else "xb") as stream:
                written.append((target, original))
                stream.seek(0)
                stream.write(data)
                stream.truncate(len(data))
            if digest(target) != hashlib.sha256(data).hexdigest():
                raise ValueError(f"Installed file checksum mismatch: {target}")
        after = native_hashes(root)
        if before != after:
            raise ValueError("Native library content changed unexpectedly")
        result = cpu_validate(root)
    except BaseException as error:
        rollback_errors = []
        for target, original in reversed(written):
            try:
                if original is None:
                    target.unlink(missing_ok=True)
                else:
                    with target.open("r+b") as stream:
                        stream.seek(0)
                        stream.write(original)
                        stream.truncate(len(original))
            except OSError as rollback_error:
                rollback_errors.append({"path": str(target), "error": str(rollback_error)})
        if rollback_errors:
            raise RuntimeError(f"Repair failed; restore remaining files from {backup}. Rollback errors: {rollback_errors}") from error
        raise
    result.update(overlay_sha256=expected_sha256, runtime_root=str(root), backup=str(backup),
                  repair_source_ref=source_ref,
                  installed_files={key: {"path": str(target), "sha256": hashlib.sha256(data).hexdigest()}
                                   for key, target, data, original in pending},
                  aot_hashes_unchanged=after, source_manifest=manifest,
                  official_generation_executed=False)
    folder = root.parent / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("official-defaults-" + stamp + ".json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("OFFICIAL_INPUT_DEFAULTS_PASS width=768 height=928 steps=50 frames=124 seed=42", flush=True)
    print("OFFICIAL_SOURCE_AND_FIRST_FRAME_SHA256_PASS", flush=True)
    print("NONOFFICIAL_ARGUMENTS_REJECTED " + json.dumps(result["rejected_nonofficial_arguments"]), flush=True)
    print("AOT_LIBRARIES_UNCHANGED no recompilation", flush=True)
    print(f"BACKUP_SAVED: {backup}", flush=True)
    print(f"REPORT_SAVED: {path}", flush=True)
    print("CPU_VALIDATION_ONLY no video generated", flush=True)
    return result


def download_overlay(source_ref, destination):
    if re.fullmatch(r"[0-9a-fA-F]{40}", source_ref) is None:
        raise ValueError("--source-ref must be a full immutable Git commit SHA")
    base = "https://raw.githubusercontent.com/Alien4546/InfiniLM/" + source_ref
    manifest_url = base + "/examples/songshan_h3/official_overlay_manifest.json"
    with urllib.request.urlopen(manifest_url) as response:
        manifest_data = response.read()
    manifest = json.loads(manifest_data)
    if set(manifest["files"]) != set(TARGETS) or set(manifest["public_source_paths"]) != set(TARGETS):
        raise ValueError("Unexpected published overlay source manifest")
    if manifest["official_spec"] != OFFICIAL_SPEC:
        raise ValueError("Published source uses a different official profile")
    destination.mkdir(parents=True, exist_ok=True)
    overlay = destination / ("official-defaults-" + source_ref + ".zip")
    with zipfile.ZipFile(overlay, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for key in TARGETS:
            relative = manifest["public_source_paths"][key]
            if not relative.startswith("examples/") or ".." in relative.split("/"):
                raise ValueError(f"Unexpected public source path: {relative}")
            with urllib.request.urlopen(base + "/" + relative) as response:
                data = response.read().replace(b"\r\n", b"\n")
            record = manifest["files"][key]
            if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Published source checksum mismatch: {relative}")
            bundle.writestr("payload/" + key, data)
        bundle.writestr("overlay_manifest.json", manifest_data)
    return overlay, digest(overlay)


def main():
    os.umask(0o007)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--source-ref", help="Download verified source files from an immutable public repair commit")
    args = parser.parse_args()
    if args.runtime_root is None:
        afs = os.environ.get("IFAB_AFS_HOME")
        if not afs:
            parser.error("Set IFAB_AFS_HOME or provide --runtime-root")
        args.runtime_root = Path(afs) / "h3-finals-recovery/h3-runtime"
    if args.overlay is not None and args.source_ref is not None:
        parser.error("Use --overlay or --source-ref, not both")
    if args.source_ref is not None:
        folder = args.runtime_root.parent / "repairs" / uuid4().hex[:12]
        overlay, expected = download_overlay(args.source_ref, folder)
        install(args.runtime_root, overlay, expected_sha256=expected, source_ref=args.source_ref)
        return
    if args.overlay is None:
        candidates = [Path(__file__).resolve().parent / "h3_official_defaults_overlay_v1.zip",
                      args.runtime_root.parent.parent / "h3-handoff/h3_official_defaults_overlay_v1.zip",
                      Path.cwd() / "h3_official_defaults_overlay_v1.zip"]
        args.overlay = next((path for path in candidates if path.is_file()), None)
        if args.overlay is None:
            parser.error("Provide --overlay pointing to h3_official_defaults_overlay_v1.zip")
    install(args.runtime_root, args.overlay.resolve(strict=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"OFFICIAL_DEFAULTS_FIX_FAILED: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
