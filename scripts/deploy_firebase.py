"""Zero-CLI Firebase Hosting deployer for ChancayPort-RoboGym.

Uses Firebase Hosting REST API v1beta1 + Google Service Account OAuth2 to deploy
`demo_chancay_3d.html` (as index.html) and all verified media in `outputs/` to
https://<project_id>.web.app. Never prints or commits secrets.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import requests
from google.auth.transport.requests import Request
from google.oauth2 import service_account

ROOT = Path(__file__).resolve().parents[1]
SCOPES = [
    "https://www.googleapis.com/auth/firebase.hosting",
    "https://www.googleapis.com/auth/cloud-platform",
]


def find_service_account() -> Path:
    matches = sorted(ROOT.glob("*firebase-adminsdk*.json"))
    if not matches:
        raise FileNotFoundError("No *firebase-adminsdk*.json service account key found in workspace root.")
    return matches[0]


def stage_public_dir() -> Path:
    public = ROOT / "public"
    if public.exists():
        shutil.rmtree(public)
    public.mkdir(parents=True, exist_ok=True)
    out_dst = public / "outputs"
    out_dst.mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT / "demo_chancay_3d.html", public / "index.html")

    src_out = ROOT / "outputs"
    copy_patterns = [
        "web_*.mp4",
        "training_dashboard.png",
        "benchmark_summary.json",
        "training_metrics.json",
    ]
    copied = []
    for pat in copy_patterns:
        for f in sorted(src_out.glob(pat)):
            shutil.copy2(f, out_dst / f.name)
            copied.append(f"outputs/{f.name}")
    print(f"[1/5] Staged public/ with index.html + {len(copied)} output asset(s): {', '.join(copied)}", flush=True)
    return public


def deploy() -> None:
    sa_path = find_service_account()
    sa_meta = json.loads(sa_path.read_text(encoding="utf-8"))
    project_id = sa_meta["project_id"]
    site_id = project_id

    creds = service_account.Credentials.from_service_account_file(str(sa_path), scopes=SCOPES)
    creds.refresh(Request())
    headers = {"Authorization": f"Bearer {creds.token}"}
    api_base = "https://firebasehosting.googleapis.com/v1beta1"

    public = stage_public_dir()

    # 2) Create new Hosting Version
    version_cfg = {
        "config": {
            "headers": [
                {
                    "glob": "**/*.mp4",
                    "headers": {"Cache-Control": "public, max-age=3600"},
                },
                {
                    "glob": "**/*.html",
                    "headers": {"Cache-Control": "no-cache"},
                },
            ]
        }
    }
    r_ver = requests.post(f"{api_base}/sites/{site_id}/versions", headers=headers, json=version_cfg, timeout=30)
    if r_ver.status_code != 200:
        raise RuntimeError(f"Create version failed ({r_ver.status_code}): {r_ver.text}")
    version_name = r_ver.json()["name"]
    print(f"[2/5] Created Hosting version: {version_name}", flush=True)

    # 3) Gzip & SHA-256 hash every file in public/
    files_map = {}
    gz_payloads = {}
    for p in sorted(public.rglob("*")):
        if not p.is_file():
            continue
        rel = "/" + p.relative_to(public).as_posix()
        raw = p.read_bytes()
        gz = gzip.compress(raw, compresslevel=6)
        digest = hashlib.sha256(gz).hexdigest()
        files_map[rel] = digest
        gz_payloads[digest] = (rel, gz)

    r_pop = requests.post(
        f"{api_base}/{version_name}:populateFiles",
        headers=headers,
        json={"files": files_map},
        timeout=60,
    )
    if r_pop.status_code != 200:
        raise RuntimeError(f"populateFiles failed ({r_pop.status_code}): {r_pop.text}")
    pop_data = r_pop.json()
    required = pop_data.get("uploadRequiredHashes", [])
    upload_url = pop_data.get("uploadUrl", "")
    print(f"[3/5] Uploading {len(required)} file(s) to Firebase CDN...", flush=True)

    # 4) Upload required gzipped blobs
    for h in required:
        rel, gz = gz_payloads[h]
        mb = len(gz) / (1024 * 1024)
        print(f"      -> {rel} ({mb:.2f} MB gzipped)...", flush=True)
        r_up = requests.post(
            f"{upload_url}/{h}",
            headers={
                "Authorization": f"Bearer {creds.token}",
                "Content-Type": "application/octet-stream",
            },
            data=gz,
            timeout=180,
        )
        if r_up.status_code != 200:
            raise RuntimeError(f"Upload failed for {rel} ({r_up.status_code}): {r_up.text}")

    # 5) Finalize version & create Release
    r_fin = requests.patch(
        f"{api_base}/{version_name}?update_mask=status",
        headers=headers,
        json={"status": "FINALIZED"},
        timeout=30,
    )
    if r_fin.status_code != 200:
        raise RuntimeError(f"Finalize failed ({r_fin.status_code}): {r_fin.text}")
    print("[4/5] Version finalized.", flush=True)

    r_rel = requests.post(
        f"{api_base}/sites/{site_id}/releases",
        headers=headers,
        params={"versionName": version_name},
        timeout=30,
    )
    if r_rel.status_code != 200:
        raise RuntimeError(f"Release failed ({r_rel.status_code}): {r_rel.text}")

    print("[5/5] DEPLOYMENT LIVE!", flush=True)
    print(f"      Primary URL : https://{site_id}.web.app", flush=True)
    print(f"      Mirror URL  : https://{site_id}.firebaseapp.com", flush=True)


if __name__ == "__main__":
    try:
        deploy()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
