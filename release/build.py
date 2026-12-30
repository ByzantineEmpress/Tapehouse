"""Build both Tapehouse Windows artifacts: portable ZIP and Inno Setup installer."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DIST = ROOT / "dist"
PACKAGING = ROOT / "release"
SPEC = PACKAGING / "tapehouse.spec"
ISS = PACKAGING / "Tapehouse.iss"

sys.path.insert(0, str(ROOT))

PORTABLE_NOTE = (
    "Tapehouse Portable Edition\r\n"
    "==========================\r\n\r\n"
    "Extract this entire folder somewhere writable (for example, Documents or a USB drive)\r\n"
    "and double-click Tapehouse.exe to run without installing.\r\n\r\n"
    "Keep portable.txt next to Tapehouse.exe so settings (Tapehouse.ini), optional AI models\r\n"
    "(tools/), and SSH worker settings (tapehouse.local.json) stay inside this folder.\r\n\r\n"
    "To remove Tapehouse Portable, close the app and delete this folder.\r\n"
    "Your captured VHS recordings stay wherever you chose to save them.\r\n"
)


def normalize_version(raw):
    """Return (release_tag, numeric_semver) for tags like v1, v1.2, or v1.2.3."""
    text = raw.strip()
    match = re.fullmatch(r"v?(\d+)(?:\.(\d+))?(?:\.(\d+))?", text)
    if not match:
        raise ValueError(f"Unsupported version format: {raw!r}. Use v1, v1.2, or v1.2.3.")
    major, minor, patch = (int(p) if p is not None else 0 for p in match.groups())
    tag = text if text.startswith("v") else f"v{text}"
    return tag, f"{major}.{minor}.{patch}"


def find_ffmpeg_dir(explicit=None):
    if explicit:
        candidate = Path(explicit).resolve()
        if (candidate / "ffmpeg.exe").is_file() and (candidate / "ffprobe.exe").is_file():
            return candidate
        raise FileNotFoundError(f"ffmpeg.exe and ffprobe.exe not found in {candidate}")
    found = shutil.which("ffmpeg")
    if found:
        candidate = Path(found).resolve().parent
        if (candidate / "ffprobe.exe").is_file():
            return candidate
    local = ROOT / "tools"
    if (local / "ffmpeg.exe").is_file() and (local / "ffprobe.exe").is_file():
        return local
    raise FileNotFoundError("FFmpeg not found. Pass --ffmpeg-dir or install ffmpeg/ffprobe on PATH.")


def find_iscc(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        candidates.append(Path(found))
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates.extend(
        [
            local_app / "Programs" / "Inno Setup 6" / "ISCC.exe",
            Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
            Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        ]
    )
    for path in candidates:
        if path and path.is_file():
            return path
    raise FileNotFoundError("Inno Setup 6 (ISCC.exe) not found. Install JRSoftware.InnoSetup.")


def write_ffmpeg_notice(ffmpeg_dir, output):
    version = sp.check_output(  # nosemgrep: gitlab.bandit.B603
        [str(ffmpeg_dir / "ffmpeg.exe"), "-version"],
        text=True,
        stderr=sp.STDOUT,
    )
    header = "\n".join(version.splitlines()[:4])
    output.write_text(
        "Tapehouse bundles unmodified FFmpeg binaries (tools/ffmpeg.exe and tools/ffprobe.exe).\n"
        "Source builds and corresponding source archives: https://www.gyan.dev/ffmpeg/builds/\n"
        "Upstream FFmpeg project: https://ffmpeg.org/download.html\n"
        "License: GNU General Public License v3.0 (see LICENSE).\n\n"
        f"{header}\n",
        encoding="utf-8",
    )


def generate_icon(ico_path):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    script = (
        "from PySide6.QtWidgets import QApplication; "
        "import setup_local, sys; "
        "app = QApplication([]); "
        "setup_local.write_ico(sys.argv[1])"
    )
    sp.check_call(  # nosemgrep: gitlab.bandit.B603
        [sys.executable, "-c", script, str(ico_path)],
        cwd=ROOT,
        env=env,
    )


def smoke_test_exe(exe_path, expected_portable=False):
    result = sp.run(  # nosemgrep: gitlab.bandit.B603
        [str(exe_path), "--self-test"],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Smoke test failed ({result.returncode}) for {exe_path}:\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    report = json.loads(result.stdout)
    if not report.get("ok"):
        raise RuntimeError(f"Smoke test reported missing items: {report}")
    if not report.get("frozen"):
        raise RuntimeError(f"Expected frozen=True in smoke test: {report}")
    if bool(report.get("portable")) != expected_portable:
        raise RuntimeError(
            f"Expected portable={expected_portable} in smoke test, got: {report}"
        )
    return report


def build_portable_zip(app_dir, zip_path):
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("Tapehouse/portable.txt", "portable\n")
        zf.writestr("Tapehouse/PORTABLE.txt", PORTABLE_NOTE)
        for path in sorted(app_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(app_dir)
            if any(part == "__pycache__" for part in rel.parts):
                continue
            if rel.name in {"portable.txt", "PORTABLE.txt", "Tapehouse.ini"}:
                continue
            zf.write(path, f"Tapehouse/{rel.as_posix()}")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_release_manifest(manifest_path, tag, semver, artifacts):
    import updater

    payload = {
        "repo": updater.REPO,
        "tag": tag,
        "version": semver,
        "assets": {
            path.name: {"sha256": sha256_file(path), "size": path.stat().st_size}
            for path in artifacts
        },
    }
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    manifest_path.write_bytes(data)
    return manifest_path


def sign_manifest_file(manifest_path, private_key_b64=None, public_key_b64=None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    import updater

    manifest_path = Path(manifest_path)
    secret = (private_key_b64 or os.environ.get("TAPEHOUSE_SIGNING_KEY") or "").strip()
    if not secret:
        raise RuntimeError("Set TAPEHOUSE_SIGNING_KEY to sign the release manifest.")
    raw_key = base64.b64decode(secret, validate=True)
    if len(raw_key) != 32:
        raise ValueError("TAPEHOUSE_SIGNING_KEY must be a base64-encoded 32-byte Ed25519 seed.")
    private_key = Ed25519PrivateKey.from_private_bytes(raw_key)
    manifest_bytes = manifest_path.read_bytes()
    signature = private_key.sign(manifest_bytes)
    expected_pub = public_key_b64 or updater.SIGNING_PUBLIC_KEY
    updater.verify_manifest(manifest_bytes, signature, public_key_b64=expected_pub)
    sig_path = manifest_path.with_name(manifest_path.name + ".sig")
    sig_path.write_bytes(signature)
    return sig_path


def build(raw_version, ffmpeg_dir=None, iscc=None, sign=False):
    tag, semver = normalize_version(raw_version)
    ff_dir = find_ffmpeg_dir(ffmpeg_dir)
    iscc_path = find_iscc(iscc)

    if BUILD.exists():
        shutil.rmtree(BUILD)
    app_dir = DIST / "Tapehouse"
    if app_dir.exists():
        shutil.rmtree(app_dir)
    BUILD.mkdir(parents=True, exist_ok=True)
    DIST.mkdir(parents=True, exist_ok=True)

    ico_path = BUILD / "Tapehouse.ico"
    generate_icon(ico_path)
    write_ffmpeg_notice(ff_dir, BUILD / "FFMPEG-SOURCE.txt")

    env = {
        **os.environ,
        "TAPEHOUSE_VERSION": semver,
        "TAPEHOUSE_FFMPEG_DIR": str(ff_dir),
        "TAPEHOUSE_ICON": str(ico_path),
    }
    print(f"Building Tapehouse {tag} ({semver}) with FFmpeg from {ff_dir}…", flush=True)
    sp.check_call(  # nosemgrep: gitlab.bandit.B603
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--workpath",
            str(BUILD / "pyinstaller"),
            "--distpath",
            str(DIST),
            str(SPEC),
        ],
        cwd=ROOT,
        env=env,
    )

    exe_path = app_dir / "Tapehouse.exe"
    if not exe_path.is_file():
        raise RuntimeError(f"Expected built executable at {exe_path}")
    print("Smoke-testing built executable (installed mode)…", flush=True)
    report = smoke_test_exe(exe_path, expected_portable=False)
    print(f"Self-test OK: providers={report['providers']}", flush=True)

    zip_path = DIST / f"Tapehouse-{tag}-portable-win64.zip"
    print(f"Creating portable archive {zip_path.name}…", flush=True)
    build_portable_zip(app_dir, zip_path)

    setup_base = f"Tapehouse-{tag}-setup-win64"
    setup_path = DIST / f"{setup_base}.exe"
    print(f"Creating installer {setup_path.name}…", flush=True)
    sp.check_call(  # nosemgrep: gitlab.bandit.B603
        [
            str(iscc_path),
            f"/DAppVersion={semver}",
            f"/DAppTag={tag}",
            f"/DSourceDir={app_dir}",
            f"/DOutputDir={DIST}",
            f"/DOutputName={setup_base}",
            f"/DIconFile={ico_path}",
            f"/DLicenseFile={ROOT / 'LICENSE'}",
            str(ISS),
        ],
        cwd=ROOT,
    )

    checksums = DIST / "SHA256SUMS.txt"
    lines = [f"{sha256_file(p)}  {p.name}" for p in (zip_path, setup_path)]
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = write_release_manifest(DIST / "release-manifest.json", tag, semver, (zip_path, setup_path))
    if sign:
        sig_path = sign_manifest_file(manifest)
        print(f"Signed and verified manifest: {sig_path.name}", flush=True)
    print("\nBuilt release artifacts:", flush=True)
    for line in lines:
        print(f"  {line}", flush=True)
    return zip_path, setup_path, checksums, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1", help="Release tag (e.g. v1, v1.0.0)")
    parser.add_argument("--ffmpeg-dir", help="Directory containing ffmpeg.exe and ffprobe.exe")
    parser.add_argument("--iscc", help="Path to Inno Setup ISCC.exe")
    parser.add_argument("--sign", action="store_true", help="Sign release-manifest.json after building")
    parser.add_argument("--sign-manifest", help="Sign an existing release-manifest.json and exit")
    args = parser.parse_args(argv)
    if args.sign_manifest:
        sig = sign_manifest_file(args.sign_manifest)
        print(f"Signed and verified: {sig}", flush=True)
        return
    build(args.version, ffmpeg_dir=args.ffmpeg_dir, iscc=args.iscc, sign=args.sign)


if __name__ == "__main__":
    main()
