"""Archive AutoDL results on the private HF dataset without putting the HF token on AutoDL.

push:   the Mac asks HF for presigned S3 upload URLs (multipart, 16 MB parts); AutoDL PUTs the LFS files
        straight to S3 over its own network; the Mac completes each upload and commits LFS pointers plus
        regular files read from LOCAL_DIR. Large files never cross the slow Mac <-> AutoDL link.
verify: every file listed in SHA256SUMS (and SHA256SUMS itself) must exist under PREFIX on HF with the
        same SHA-256 (LFS digest, or the downloaded bytes for regular files).

    python hf_transfer.py push   --port P --remote-dir DIR --local-dir DIR --prefix PATH --summary TEXT
    python hf_transfer.py verify --local-dir DIR --prefix PATH [--revision SHA]

LOCAL_DIR must hold SHA256SUMS and every non-LFS file. Needs huggingface_hub and httpx2 (the hf CLI's env).
"""
import argparse
import base64
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx2 as httpx
from huggingface_hub import HfApi, get_token, hf_hub_download

REPO = "your-org/your-run-archive"  # the private Hugging Face dataset that holds your fixed inputs and run archives
HOST = "user@gpu-host"  # set to your GPU machine, or pass --host
PUSH_PARTS = r'''
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
plan = json.load(sys.stdin)
chunk = plan.get("chunk") or plan["size"]
def put(index):
    with open(plan["path"], "rb") as f:
        f.seek(index * chunk)
        data = f.read(chunk)
    for attempt in range(5):
        try:
            req = urllib.request.Request(plan["urls"][index], data=data, method="PUT")
            with urllib.request.urlopen(req, timeout=300) as resp:
                return {"partNumber": index + 1, "etag": resp.headers.get("ETag", "").strip('"')}
        except Exception as error:
            last = error
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"part {index + 1} failed: {last}")
start = time.time()
with ThreadPoolExecutor(8) as pool:
    parts = list(pool.map(put, range(len(plan["urls"]))))
print(json.dumps({"parts": parts, "seconds": round(time.time() - start, 1)}))
'''


def manifest(local):
    rows = [line.split("  ", 1) for line in (local / "SHA256SUMS").read_text().splitlines()]
    rows.append([hashlib.sha256((local / "SHA256SUMS").read_bytes()).hexdigest(), "SHA256SUMS"])
    return rows


def push(a):
    auth = {"Authorization": f"Bearer {get_token()}"}
    lfs_headers = {**auth, "Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-p", str(a.port), a.host]
    listing = subprocess.run(ssh + [f"cd {a.remote_dir} && sha256sum -c --quiet SHA256SUMS && "
                                    "cut -c 67- SHA256SUMS | xargs stat -c '%s %n' && stat -c '%s %n' SHA256SUMS"],
                             capture_output=True, text=True, check=True).stdout
    sizes = {name: int(size) for size, name in (line.split(" ", 1) for line in listing.splitlines())}
    rows = [(digest, sizes[name], name) for digest, name in manifest(a.local_dir)]
    pre = httpx.post(f"https://huggingface.co/api/datasets/{REPO}/preupload/main", headers=auth, timeout=60, json={
        "files": [{"path": f"{a.prefix}/{p}", "size": s, "sample": base64.b64encode(b"\0").decode()} for _, s, p in rows]})
    pre.raise_for_status()
    mode = {f["path"][len(a.prefix) + 1:]: f["uploadMode"] for f in pre.json()["files"]}
    for oid, size, path in rows:
        if mode[path] != "lfs":
            continue
        for attempt in range(3):
            r = httpx.post(f"https://huggingface.co/datasets/{REPO}.git/info/lfs/objects/batch", headers=lfs_headers,
                           timeout=60, json={"operation": "upload", "transfers": ["basic", "multipart"],
                                             "hash_algo": "sha256", "objects": [{"oid": oid, "size": size}]})
            r.raise_for_status()
            body = r.json()
            obj = body["objects"][0]
            if obj.get("error"):
                raise RuntimeError(f"{path}: {obj['error']}")
            actions = obj.get("actions") or {}
            if "upload" not in actions:
                print(f"already on HF: {path}", flush=True)
                break
            upload, multipart = actions["upload"], body.get("transfer") == "multipart"
            header = upload.get("header") or {}
            plan = {"path": f"{a.remote_dir}/{path}", "size": size,
                    "chunk": int(header["chunk_size"]) if multipart else size,
                    "urls": [header[k] for k in sorted(k for k in header if k.isdigit())] if multipart else [upload["href"]]}
            script = f"umask 077; cat > /tmp/.hf_push_parts.py <<'PYEOF'\n{PUSH_PARTS}\nPYEOF\n/root/miniconda3/bin/python -I /tmp/.hf_push_parts.py"
            proc = subprocess.run(ssh + [script], input=json.dumps(plan), capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"push failed for {path} (attempt {attempt + 1}): {proc.stderr.strip()[-300:]}", flush=True)
                time.sleep(20)
                continue
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            if multipart:
                httpx.post(upload["href"], headers=lfs_headers, timeout=300,
                           json={"oid": oid, "parts": result["parts"]}).raise_for_status()
            if "verify" in actions:
                v = actions["verify"]
                httpx.post(v["href"], headers={**lfs_headers, **(v.get("header") or {})}, timeout=120,
                           json={"oid": oid, "size": size}).raise_for_status()
            print(f"uploaded {path}: {size / 1e6:.0f} MB in {result['seconds']} s", flush=True)
            break
        else:
            sys.exit(f"giving up on {path}")
    lines = [{"key": "header", "value": {"summary": a.summary, "description": a.description}}]
    for oid, size, path in rows:
        if mode[path] == "lfs":
            lines.append({"key": "lfsFile", "value": {"path": f"{a.prefix}/{path}", "algo": "sha256", "oid": oid, "size": size}})
        else:
            content = (a.local_dir / path).read_bytes()
            if hashlib.sha256(content).hexdigest() != oid:
                sys.exit(f"local copy differs from SHA256SUMS: {path}")
            lines.append({"key": "file", "value": {"path": f"{a.prefix}/{path}", "encoding": "base64",
                                                   "content": base64.b64encode(content).decode()}})
    r = httpx.post(f"https://huggingface.co/api/datasets/{REPO}/commit/main", timeout=300,
                   content="\n".join(json.dumps(x) for x in lines), headers={**auth, "Content-Type": "application/x-ndjson"})
    r.raise_for_status()
    print(f"commit {r.json()['commitOid']}", flush=True)


def verify(a):
    rows = manifest(a.local_dir)
    paths = [f"{a.prefix}/{name}" for _, name in rows]
    info = {}
    for i in range(0, len(paths), 50):
        for item in HfApi().get_paths_info(REPO, paths[i:i + 50], repo_type="dataset", revision=a.revision):
            info[item.path] = item
    bad = 0
    for digest, name in rows:
        item = info.get(f"{a.prefix}/{name}")
        if item is None:
            print("MISSING", name)
            bad += 1
            continue
        if item.lfs is not None:
            actual = item.lfs.sha256
        else:
            local = hf_hub_download(REPO, f"{a.prefix}/{name}", repo_type="dataset", revision=a.revision,
                                    force_download=True)
            actual = hashlib.sha256(Path(local).read_bytes()).hexdigest()
        if actual != digest:
            print("MISMATCH", name)
            bad += 1
    print(f"checked {len(rows)} files on HF, {bad} problems")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("push")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default=HOST)
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--description", default="")
    v = sub.add_parser("verify")
    v.add_argument("--revision")
    for parser in (p, v):
        parser.add_argument("--local-dir", type=Path, required=True)
        parser.add_argument("--prefix", required=True)
    a = ap.parse_args()
    a.prefix = a.prefix.strip("/")
    sys.exit(push(a) if a.command == "push" else verify(a))


if __name__ == "__main__":
    main()
