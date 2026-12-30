"""Security and verification tests for the signed Tapehouse updater."""

import base64
import hashlib
import io
import json
import subprocess as sp  # nosemgrep: gitlab.bandit.B404
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

import updater
from release import build


def make_keypair():
    priv = Ed25519PrivateKey.generate()
    priv_b64 = base64.b64encode(
        priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    ).decode("ascii")
    pub_b64 = base64.b64encode(
        priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    ).decode("ascii")
    return priv, priv_b64, pub_b64


class FakeResponse(io.BytesIO):
    def __init__(self, data, url):
        super().__init__(data)
        self._url = url

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class FakeOpener:
    def __init__(self, routes):
        self.routes = routes

    def open(self, request, timeout=30):
        url = request.full_url
        if url not in self.routes:
            raise AssertionError(f"Unexpected URL requested: {url}")
        payload, final_url = self.routes[url]
        return FakeResponse(payload, final_url)


def make_release(priv, tag="v2", version="2.0.0", repo=updater.REPO, installer_bytes=b"fake-setup-exe",
                 manifest_override=None, asset_url_override=None, asset_size_override=None,
                 sig_override=None, prerelease=False, draft=False):
    installer_name = f"Tapehouse-{tag}-setup-win64.exe"
    prefix = f"{updater.DOWNLOAD_PREFIX}{tag}/"
    manifest = {
        "repo": repo,
        "tag": tag,
        "version": version,
        "assets": {
            installer_name: {
                "sha256": hashlib.sha256(installer_bytes).hexdigest(),
                "size": len(installer_bytes),
            }
        },
    }
    if manifest_override:
        manifest.update(manifest_override)
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    sig_bytes = sig_override if sig_override is not None else priv.sign(manifest_bytes)
    release = {
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "body": "Bug fixes and improvements",
        "assets": [
            {
                "name": updater.MANIFEST_NAME,
                "browser_download_url": f"{prefix}{updater.MANIFEST_NAME}",
                "size": len(manifest_bytes),
            },
            {
                "name": updater.SIGNATURE_NAME,
                "browser_download_url": f"{prefix}{updater.SIGNATURE_NAME}",
                "size": len(sig_bytes),
            },
            {
                "name": installer_name,
                "browser_download_url": asset_url_override or f"{prefix}{installer_name}",
                "size": asset_size_override if asset_size_override is not None else len(installer_bytes),
            },
        ],
    }
    routes = {
        updater.API_LATEST_URL: (json.dumps(release).encode("utf-8"), updater.API_LATEST_URL),
        f"{prefix}{updater.MANIFEST_NAME}": (manifest_bytes, f"https://objects.githubusercontent.com/{tag}/m"),
        f"{prefix}{updater.SIGNATURE_NAME}": (sig_bytes, f"https://objects.githubusercontent.com/{tag}/s"),
        f"{prefix}{installer_name}": (installer_bytes, f"https://objects.githubusercontent.com/{tag}/i"),
    }
    return FakeOpener(routes), installer_bytes


class UpdaterSecurityTests(unittest.TestCase):
    def test_valid_signed_newer_release_and_download(self):
        priv, _priv_b64, pub_b64 = make_keypair()
        opener, payload = make_release(priv, tag="v2", version="2.0.0", installer_bytes=b"Tapehouse-Setup" * 100)
        info = updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)
        self.assertIsNotNone(info)
        self.assertEqual(info.tag, "v2")
        self.assertEqual(info.version, "2.0.0")
        progress = []
        dest = updater.download_and_verify(
            info,
            progress=lambda d, t: progress.append((d, t)),
            stop=threading.Event(),
            opener=opener,
        )
        try:
            self.assertEqual(dest.read_bytes(), payload)
            self.assertTrue(progress)
            with patch.object(sp, "Popen") as popen:
                updater.launch_installer(dest, info.expected_sha256)
                popen.assert_called_once()
                self.assertEqual(popen.call_args.args[0][0], str(dest))
        finally:
            dest.parent.rmdir() if not any(dest.parent.iterdir()) else __import__("shutil").rmtree(dest.parent)

    def test_same_version_returns_none_and_older_is_blocked(self):
        priv, _priv_b64, pub_b64 = make_keypair()
        same_opener, _ = make_release(priv, tag="v1", version="1.0.0")
        self.assertIsNone(updater.check_for_update("1.0.0", opener=same_opener, public_key_b64=pub_b64))
        old_opener, _ = make_release(priv, tag="v1", version="1.0.0")
        with self.assertRaisesRegex(updater.UpdateError, "older"):
            updater.check_for_update("2.0.0", opener=old_opener, public_key_b64=pub_b64)

    def test_wrong_key_tampered_manifest_and_bad_repo_are_blocked(self):
        priv, _priv_b64, pub_b64 = make_keypair()
        attacker_priv, _attacker_priv_b64, _attacker_pub_b64 = make_keypair()

        # Signed by attacker key
        opener, _ = make_release(attacker_priv, tag="v2", version="2.0.0")
        with self.assertRaisesRegex(updater.UpdateError, "signature"):
            updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)

        # Truncated signature
        opener, _ = make_release(priv, tag="v2", version="2.0.0", sig_override=b"short")
        with self.assertRaisesRegex(updater.UpdateError, "signature"):
            updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)

        # Tampered manifest bytes after signing
        opener, _ = make_release(priv, tag="v2", version="2.0.0")
        m_url = f"{updater.DOWNLOAD_PREFIX}v2/{updater.MANIFEST_NAME}"
        raw, final = opener.routes[m_url]
        opener.routes[m_url] = (raw.replace(b"2.0.0", b"9.0.0"), final)
        with self.assertRaisesRegex(updater.UpdateError, "signature"):
            updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)

        # Valid signature, wrong repo
        opener, _ = make_release(priv, tag="v2", version="2.0.0", repo="evil/Tapehouse")
        with self.assertRaisesRegex(updater.UpdateError, "different repository"):
            updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)

        # Valid signature, mismatched tag
        opener, _ = make_release(priv, tag="v2", version="2.0.0", manifest_override={"tag": "v3"})
        with self.assertRaisesRegex(updater.UpdateError, "tag does not match"):
            updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)

    def test_url_and_redirect_validation(self):
        for bad in (
            "http://github.com/ByzantineEmpress/Tapehouse/releases/download/v2/a.exe",
            "https://evil.example/ByzantineEmpress/Tapehouse/releases/download/v2/a.exe",
            "https://user:pass@github.com/ByzantineEmpress/Tapehouse/releases/download/v2/a.exe",
            "https://github.com:8443/ByzantineEmpress/Tapehouse/releases/download/v2/a.exe",
            "file:///C:/evil.exe",
        ):
            with self.assertRaises(updater.UpdateError):
                updater.validate_url(bad)

        priv, _priv_b64, pub_b64 = make_keypair()
        opener, _ = make_release(
            priv,
            tag="v2",
            version="2.0.0",
            asset_url_override="https://github.com/attacker/Tapehouse/releases/download/v2/Tapehouse-v2-setup-win64.exe",
        )
        with self.assertRaisesRegex(updater.UpdateError, "unexpected download URL"):
            updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)

    def test_tampered_download_and_toctou_before_launch_are_blocked(self):
        priv, _priv_b64, pub_b64 = make_keypair()
        opener, payload = make_release(priv, tag="v2", version="2.0.0", installer_bytes=b"A" * 64)
        info = updater.check_for_update("1.0.0", opener=opener, public_key_b64=pub_b64)
        i_url = info.installer_url
        opener.routes[i_url] = (b"B" * len(payload), "https://objects.githubusercontent.com/v2/i")
        with self.assertRaisesRegex(updater.UpdateError, "SHA-256"):
            updater.download_and_verify(info, opener=opener)

        # Oversized payload rejected before finishing
        opener.routes[i_url] = (b"A" * (len(payload) + 1), "https://objects.githubusercontent.com/v2/i")
        with self.assertRaisesRegex(updater.UpdateError, "exceeded its signed size"):
            updater.download_and_verify(info, opener=opener)

        # File mutated between download and launch
        with tempfile.TemporaryDirectory() as d:
            setup = Path(d) / info.installer_name
            setup.write_bytes(b"tampered")
            with patch.object(sp, "Popen") as popen, self.assertRaisesRegex(updater.UpdateError, "changed"):
                updater.launch_installer(setup, info.expected_sha256)
                popen.assert_not_called()

    def test_build_sign_manifest_round_trip(self):
        priv, priv_b64, pub_b64 = make_keypair()
        with tempfile.TemporaryDirectory() as d:
            artifact = Path(d) / "Tapehouse-v1-setup-win64.exe"
            artifact.write_bytes(b"hello")
            manifest = Path(d) / "release-manifest.json"
            build.write_release_manifest(manifest, "v1", "1.0.0", [artifact])
            sig = build.sign_manifest_file(manifest, private_key_b64=priv_b64, public_key_b64=pub_b64)
            verified = updater.verify_manifest(manifest.read_bytes(), sig.read_bytes(), public_key_b64=pub_b64)
            self.assertEqual(verified["repo"], updater.REPO)
            self.assertEqual(verified["tag"], "v1")
            self.assertEqual(verified["version"], "1.0.0")
            # Also confirm embedded production public key is valid 32-byte Ed25519
            self.assertIsNotNone(updater.load_public_key())
            _ = priv
