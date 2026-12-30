"""Signed update checker and verifier for installed Tapehouse builds."""

import base64
import hashlib
import hmac
import json
import re
import shutil
import ssl
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

REPO = "ByzantineEmpress/Tapehouse"
SIGNING_PUBLIC_KEY = "kOJgB1cWv3bf14CgEmwwgPobtxw0fqzbgIhgW4gQXSs="
API_LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
DOWNLOAD_PREFIX = f"https://github.com/{REPO}/releases/download/"
MANIFEST_NAME = "release-manifest.json"
SIGNATURE_NAME = "release-manifest.json.sig"
ALLOWED_REDIRECT_HOSTS = frozenset(
    {
        "api.github.com",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
INSTALLER_NAME_RE = re.compile(r"^Tapehouse-v\d+(?:\.\d+){0,2}-setup-win64\.exe$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
VERSION_RE = re.compile(r"^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?$")
MAX_JSON_BYTES = 256 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
SIGNATURE_BYTES = 64
MAX_INSTALLER_BYTES = 1024 * 1024 * 1024
CHUNK_BYTES = 256 * 1024
TEMP_PREFIX = "tapehouse-update-"


class UpdateError(RuntimeError):
    """Raised when an update cannot be safely fetched or verified."""


@dataclass(frozen=True)
class UpdateInfo:
    tag: str
    version: str
    notes: str
    installer_name: str
    installer_url: str
    expected_sha256: str
    expected_size: int


def parse_version(raw):
    text = str(raw).strip()
    match = VERSION_RE.fullmatch(text)
    if not match:
        raise UpdateError(f"Invalid version format: {text!r}")
    return tuple(int(part) if part is not None else 0 for part in match.groups())


def validate_url(url, *, allowed_hosts=ALLOWED_REDIRECT_HOSTS, prefix=None):
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme != "https":
        raise UpdateError("Update blocked: non-HTTPS URL rejected.")
    if parsed.username or parsed.password:
        raise UpdateError("Update blocked: URL credentials rejected.")
    if parsed.port not in (None, 443):
        raise UpdateError("Update blocked: unexpected port rejected.")
    if host not in allowed_hosts:
        raise UpdateError(f"Update blocked: untrusted host {host!r}.")
    if prefix is not None and not url.startswith(prefix):
        raise UpdateError("Update blocked: asset URL does not belong to Tapehouse's repository.")
    return url


class _StrictRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def build_opener():
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=context),
        _StrictRedirectHandler(),
    )


def _app_version():
    import engine

    return engine.VERSION


def _read_bounded(url, max_bytes, *, opener=None, prefix=None, exact_bytes=None, accept=None):
    validate_url(url, prefix=prefix)
    headers = {"User-Agent": f"Tapehouse/{_app_version()}"}
    if accept:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    client = opener or build_opener()
    try:
        with client.open(request, timeout=30) as response:
            final_url = response.geturl()
            if final_url:
                validate_url(final_url)
            data = response.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        raise UpdateError(f"Update server returned HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ssl.SSLError) as exc:
        raise UpdateError(f"Could not contact GitHub Releases: {exc}") from exc
    if len(data) > max_bytes:
        raise UpdateError("Update blocked: downloaded metadata exceeded size limit.")
    if exact_bytes is not None and len(data) != exact_bytes:
        raise UpdateError("Update blocked: unexpected signature size.")
    return data


def load_public_key(public_key_b64=SIGNING_PUBLIC_KEY):
    try:
        raw = base64.b64decode(public_key_b64, validate=True)
        if len(raw) != 32:
            raise ValueError("Ed25519 public key must be 32 bytes.")
        return Ed25519PublicKey.from_public_bytes(raw)
    except (ValueError, TypeError) as exc:
        raise UpdateError(f"Invalid update signing key configuration: {exc}") from exc


def verify_manifest(manifest_bytes, signature_bytes, public_key_b64=SIGNING_PUBLIC_KEY):
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise UpdateError("Update blocked: release manifest is too large.")
    if len(signature_bytes) != SIGNATURE_BYTES:
        raise UpdateError("Update blocked: release signature has invalid length.")
    key = load_public_key(public_key_b64)
    try:
        key.verify(signature_bytes, manifest_bytes)
    except InvalidSignature as exc:
        raise UpdateError(
            "Update blocked: digital signature verification failed. This file may be tampered with."
        ) from exc
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise UpdateError("Update blocked: signed manifest is not valid JSON.") from exc
    if not isinstance(manifest, dict):
        raise UpdateError("Update blocked: signed manifest has invalid structure.")
    return manifest


def _asset_map(release, tag):
    expected_prefix = f"{DOWNLOAD_PREFIX}{tag}/"
    assets = {}
    for entry in release.get("assets") or []:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        url = entry.get("browser_download_url")
        size = entry.get("size")
        if not isinstance(name, str) or not isinstance(url, str):
            continue
        if name in assets:
            raise UpdateError(f"Update blocked: duplicate release asset {name!r}.")
        assets[name] = {"name": name, "url": url, "size": size, "prefix": expected_prefix}
    return assets


def _check_asset_url(asset):
    name = asset["name"]
    prefix = asset["prefix"]
    if asset["url"] != f"{prefix}{name}":
        raise UpdateError(f"Update blocked: unexpected download URL for {name!r}.")
    validate_url(asset["url"], allowed_hosts={"github.com"}, prefix=prefix)
    return asset["url"]


def check_for_update(current_version=None, *, opener=None, public_key_b64=SIGNING_PUBLIC_KEY):
    """Return UpdateInfo if a newer cryptographically verified release exists, else None."""
    current = parse_version(current_version or _app_version())
    raw = _read_bounded(
        API_LATEST_URL,
        MAX_JSON_BYTES,
        opener=opener,
        prefix=API_LATEST_URL,
        accept="application/vnd.github+json",
    )
    try:
        release = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise UpdateError("Update blocked: invalid response from GitHub Releases.") from exc
    if not isinstance(release, dict):
        raise UpdateError("Update blocked: invalid release response structure.")
    if release.get("draft") or release.get("prerelease"):
        return None

    tag = release.get("tag_name")
    if not isinstance(tag, str) or not VERSION_RE.fullmatch(tag):
        raise UpdateError("Update blocked: invalid release tag.")
    assets = _asset_map(release, tag)
    if MANIFEST_NAME not in assets or SIGNATURE_NAME not in assets:
        raise UpdateError("Update blocked: release is missing its signed manifest.")
    installers = [name for name in assets if INSTALLER_NAME_RE.fullmatch(name)]
    if len(installers) != 1:
        raise UpdateError("Update blocked: release must contain exactly one Windows installer.")
    installer_name = installers[0]
    expected_installer = f"Tapehouse-{tag}-setup-win64.exe"
    if installer_name != expected_installer:
        raise UpdateError("Update blocked: installer filename does not match the release tag.")

    manifest_url = _check_asset_url(assets[MANIFEST_NAME])
    sig_url = _check_asset_url(assets[SIGNATURE_NAME])
    installer_url = _check_asset_url(assets[installer_name])

    manifest_bytes = _read_bounded(manifest_url, MAX_MANIFEST_BYTES, opener=opener)
    sig_bytes = _read_bounded(
        sig_url,
        SIGNATURE_BYTES,
        opener=opener,
        exact_bytes=SIGNATURE_BYTES,
    )
    manifest = verify_manifest(manifest_bytes, sig_bytes, public_key_b64=public_key_b64)

    if manifest.get("repo") != REPO:
        raise UpdateError("Update blocked: signed manifest belongs to a different repository.")
    if manifest.get("tag") != tag:
        raise UpdateError("Update blocked: signed manifest tag does not match the release.")
    version_text = manifest.get("version")
    if not isinstance(version_text, str):
        raise UpdateError("Update blocked: signed manifest is missing a version.")
    remote_version = parse_version(version_text)
    if remote_version < current:
        raise UpdateError("Update blocked: remote release is older than this installed version.")
    if remote_version == current:
        return None

    manifest_assets = manifest.get("assets")
    if not isinstance(manifest_assets, dict) or installer_name not in manifest_assets:
        raise UpdateError("Update blocked: installer is missing from the signed manifest.")
    meta = manifest_assets[installer_name]
    if not isinstance(meta, dict):
        raise UpdateError("Update blocked: invalid installer entry in signed manifest.")
    expected_sha = meta.get("sha256")
    expected_size = meta.get("size")
    if not isinstance(expected_sha, str) or not HEX64_RE.fullmatch(expected_sha):
        raise UpdateError("Update blocked: invalid SHA-256 digest in signed manifest.")
    if (
        isinstance(expected_size, bool)
        or not isinstance(expected_size, int)
        or not 0 < expected_size <= MAX_INSTALLER_BYTES
    ):
        raise UpdateError("Update blocked: invalid installer size in signed manifest.")
    if assets[installer_name]["size"] != expected_size:
        raise UpdateError("Update blocked: release asset size does not match signed manifest.")

    notes = str(release.get("body") or "").strip()[:4000]
    return UpdateInfo(
        tag=tag,
        version=version_text,
        notes=notes,
        installer_name=installer_name,
        installer_url=installer_url,
        expected_sha256=expected_sha,
        expected_size=expected_size,
    )


def cleanup_old_downloads(max_age_seconds=3600):
    now = time.time()
    temp_root = Path(tempfile.gettempdir())
    for entry in temp_root.glob(f"{TEMP_PREFIX}*"):
        if not entry.is_dir():
            continue
        try:
            if now - entry.stat().st_mtime > max_age_seconds:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_verify(info, *, progress=None, stop=None, opener=None):
    """Stream the installer into a private temp directory and verify exact size + SHA-256."""
    if not INSTALLER_NAME_RE.fullmatch(info.installer_name):
        raise UpdateError("Update blocked: invalid installer filename.")
    expected_url = f"{DOWNLOAD_PREFIX}{info.tag}/{info.installer_name}"
    if info.installer_url != expected_url:
        raise UpdateError("Update blocked: installer URL does not match Tapehouse's repository.")
    validate_url(info.installer_url, allowed_hosts={"github.com"}, prefix=expected_url)
    if not HEX64_RE.fullmatch(info.expected_sha256):
        raise UpdateError("Update blocked: invalid expected checksum.")
    if not 0 < info.expected_size <= MAX_INSTALLER_BYTES:
        raise UpdateError("Update blocked: invalid expected installer size.")

    cleanup_old_downloads()
    temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    dest = temp_dir / info.installer_name
    client = opener or build_opener()
    request = urllib.request.Request(
        info.installer_url,
        headers={"User-Agent": f"Tapehouse/{_app_version()}"},
    )
    digest = hashlib.sha256()
    written = 0
    try:
        with client.open(request, timeout=60) as response, dest.open("wb") as handle:
            final_url = response.geturl()
            if final_url:
                validate_url(final_url)
            while True:
                if stop is not None and stop.is_set():
                    raise InterruptedError("Update cancelled.")
                chunk = response.read(CHUNK_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if written > info.expected_size:
                    raise UpdateError("Update blocked: installer exceeded its signed size.")
                handle.write(chunk)
                digest.update(chunk)
                if progress is not None:
                    progress(written, info.expected_size)
        if written != info.expected_size:
            raise UpdateError("Update blocked: downloaded installer was incomplete.")
        if not hmac.compare_digest(digest.hexdigest(), info.expected_sha256):
            raise UpdateError("Update blocked: installer SHA-256 did not match the signed manifest.")
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return dest


def launch_installer(installer_path, expected_sha256):
    """Re-verify the downloaded file immediately before execution and launch silently."""
    path = Path(installer_path)
    if not path.is_file() or not INSTALLER_NAME_RE.fullmatch(path.name):
        raise UpdateError("Update blocked: verified installer file is missing.")
    if not hmac.compare_digest(file_sha256(path), expected_sha256):
        raise UpdateError("Update blocked: installer changed before launch.")
    sp.Popen(  # nosemgrep: gitlab.bandit.B603
        [str(path), "/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"],
        close_fds=True,
    )
