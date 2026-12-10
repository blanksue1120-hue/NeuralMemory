"""Fetch and verify the official, pinned Qwen3-1.7B files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import msvcrt
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
PARTS = ROOT / ".cache" / "download"
REPO = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
HF = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
MIRROR = f"https://modelscope.cn/models/{REPO}/resolve/master/"
METADATA = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
MIRROR_METADATA = (
    f"https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=true"
)
FILES = (
    "LICENSE", "README.md", "config.json", "generation_config.json", "merges.txt",
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
CHUNK = 1024**2
BLOCK = 128 * CHUNK


def fingerprint(path, algorithm):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def verify(item, path):
    size = item["size"]
    if path.stat().st_size != size:
        raise ValueError(f"Size mismatch: {path.name}")
    if item.get("lfs"):
        digest = fingerprint(path, "sha256")
        if digest != item["lfs"]["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path.name}")
    else:
        contents = path.read_bytes()
        if hashlib.sha1(f"blob {size}\0".encode() + contents).hexdigest() != item["blobId"]:
            raise ValueError(f"Git blob mismatch: {path.name}")
        digest = hashlib.sha256(contents).hexdigest()
    return digest


def open_url(url, headers=None):
    return urlopen(Request(url, headers=headers or {}), timeout=40)


def grab_range(name, size, partial, first, last):
    requested_range = f"bytes={first}-{last}"
    expected = f"bytes {first}-{last}/{size}"
    with open_url(MIRROR + name, {"Range": requested_range, "Accept-Encoding": "identity"}) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise OSError(f"Unexpected range response: {response.status}")
        position = first
        with partial.open("ab") as handle:
            while chunk := response.read(CHUNK):
                if position + len(chunk) > last + 1:
                    raise OSError("Response exceeded the requested interval")
                handle.write(chunk)
                position += len(chunk)
        if position != last + 1:
            raise OSError("Incomplete range response")


def download(item):
    name = item["rfilename"]
    destination = MODEL / name
    if destination.exists():
        return name, verify(item, destination)
    partial = PARTS / f"{name}.{item['blobId']}.part"
    if item.get("lfs"):
        size = item["size"]
        failures = 0
        reported_bucket = -1
        while (first := partial.stat().st_size if partial.exists() else 0) < size:
            try:
                grab_range(name, size, partial, first, min(first + BLOCK, size) - 1)
            except (OSError, HTTPException) as error:
                failures += 1
                print(f"{name}: {type(error).__name__}, retry {failures}/5", flush=True)
                if failures >= 5:
                    raise RuntimeError(f"Download paused for {name}. Rerun to resume.") from None
                sleep(min(2**failures, 12))
                continue
            failures = 0
            downloaded = partial.stat().st_size
            bucket = downloaded * 10 // size
            if bucket > reported_bucket:
                print(f"{name}: {downloaded:,}/{size:,} bytes", flush=True)
                reported_bucket = bucket
    else:
        with open_url(HF + name) as response:
            partial.write_bytes(response.read(item["size"] + 1))
    digest = verify(item, partial)
    partial.rename(destination)
    print(f"Verified {name}: {item['size']:,} bytes", flush=True)
    return name, digest


def verify_local():
    manifest = MODEL / "SHA256SUMS.txt"
    checksums = dict(line.split("  ", 1)[::-1] for line in manifest.read_text(encoding="ascii").splitlines())
    if set(checksums) != set(FILES):
        raise ValueError(f"Unexpected file list in {manifest}")
    for name in FILES:
        if fingerprint(MODEL / name, "sha256") != checksums[name]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        print(f"Verified {name}", flush=True)


def install():
    with open_url(METADATA) as response:
        pinned = json.load(response)
    if pinned["sha"] != REVISION:
        raise ValueError("Unexpected Hugging Face revision")
    entries = {item["rfilename"]: item for item in pinned["siblings"]}
    items = [entries[name] for name in FILES]
    if any(item.get("lfs") and not (MODEL / item["rfilename"]).exists() for item in items):
        with open_url(MIRROR_METADATA) as response:
            mirrors = {item["Name"]: item for item in json.load(response)["Data"]["Files"]}
        for item in items:
            if item.get("lfs"):
                mirror = mirrors.get(item["rfilename"], {})
                if (mirror.get("Size"), mirror.get("Sha256")) != (item["size"], item["lfs"]["sha256"]):
                    raise ValueError(f"Mirror differs from pinned Hugging Face file: {item['rfilename']}")

    with ThreadPoolExecutor(max_workers=4) as workers:
        checksums = dict(workers.map(download, items))
    text = "".join(f"{checksums[name]}  {name}\n" for name in sorted(checksums))
    manifest = MODEL / "SHA256SUMS.txt"
    if manifest.exists():
        if manifest.read_text(encoding="ascii") != text:
            raise ValueError(f"Existing manifest differs: {manifest}")
    else:
        pending = PARTS / manifest.name
        pending.write_text(text, encoding="ascii")
        pending.rename(manifest)
    print(f"Verified {len(items)} files, {sum(item['size'] for item in items):,} bytes at {MODEL}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check local files against SHA256SUMS.txt offline.")
    args = parser.parse_args()
    if args.verify:
        verify_local()
        return

    MODEL.mkdir(exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    with (PARTS / ".download.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Cannot lock the download directory.") from error
        install()


if __name__ == "__main__":
    main()
