"""Download and verify the pinned Qwen3-4B snapshot on the project drive."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from time import sleep


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-4B"
CACHE = ROOT / ".cache"
PARTS = CACHE / "modelscope"
REPO = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
MIRROR_API = f"https://modelscope.cn/api/v1/models/{REPO}/repo/files"
MIRROR_FILES = f"https://modelscope.cn/models/{REPO}/resolve/master/"
BLOCK = 128 * 1024**2


def verify(item, path):
    if path.stat().st_size != item.size:
        raise ValueError(f"Size mismatch for {path.name}")
    if item.lfs:
        with path.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        if sha256 != item.lfs.sha256:
            raise ValueError(f"LFS SHA-256 mismatch for {path.name}")
        return sha256

    contents = path.read_bytes()
    git_header = f"blob {item.size}\0".encode()
    if hashlib.sha1(git_header + contents).hexdigest() != item.blob_id:
        raise ValueError(f"Git blob mismatch for {path.name}")
    return hashlib.sha256(contents).hexdigest()


def download_shard(item):
    import requests

    name = item.rfilename
    destination = MODEL / name
    if destination.is_file():
        return name, verify(item, destination)

    partial = PARTS / f"{name}.{item.lfs.sha256}.part"
    failure_count = 0
    printed_bucket = -1
    with requests.Session() as session:
        while True:
            first = partial.stat().st_size if partial.exists() else 0
            if first >= item.size:
                break
            last = min(first + BLOCK, item.size) - 1
            requested_range = f"bytes={first}-{last}"
            try:
                with session.get(
                    MIRROR_FILES + name, headers={"Range": requested_range},
                    stream=True, timeout=(15, 45),
                ) as response:
                    response.raise_for_status()
                    expected = f"bytes {first}-{last}/{item.size}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Unexpected range response ({response.status_code})")
                    position = first
                    with partial.open("ab") as handle:
                        for chunk in response.iter_content(1024**2):
                            if position + len(chunk) > last + 1:
                                raise OSError("Response exceeded the requested interval")
                            handle.write(chunk)
                            position += len(chunk)
                    if position != last + 1:
                        raise OSError("Incomplete range response")
                failure_count = 0
                bucket = position * 10 // item.size
                if bucket > printed_bucket:
                    print(f"{name}: {position:,}/{item.size:,} bytes", flush=True)
                    printed_bucket = bucket
            except (requests.RequestException, OSError) as error:
                failure_count += 1
                print(f"{name}: {type(error).__name__}; retry {failure_count}/5", flush=True)
                if failure_count >= 5:
                    raise RuntimeError(f"Download paused for {name}; rerun to resume") from None
                sleep(min(2**failure_count, 12))

    sha256 = verify(item, partial)
    partial.replace(destination)
    print(f"Verified {name}: {item.size:,} bytes", flush=True)
    return name, sha256


def main():
    for relative in ("tmp", "huggingface", "huggingface/hub", "huggingface/xet", "modelscope"):
        (CACHE / relative).mkdir(parents=True, exist_ok=True)
    for variable, relative in {
        "TEMP": "tmp", "TMP": "tmp", "HF_HOME": "huggingface",
        "HF_HUB_CACHE": "huggingface/hub", "HF_XET_CACHE": "huggingface/xet",
    }.items():
        os.environ[variable] = str(CACHE / relative)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    import requests
    from huggingface_hub import HfApi, hf_hub_download

    MODEL.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, token=False)
    if info.sha != REVISION:
        raise RuntimeError(f"Expected {REVISION}, got {info.sha}")
    files = [item for item in info.siblings if item.rfilename != ".gitattributes"]
    with requests.get(MIRROR_API, params={"Revision": "master", "Recursive": "true"}, timeout=30) as response:
        response.raise_for_status()
        mirror_files = {entry["Name"]: entry for entry in response.json()["Data"]["Files"]}
    shards = [item for item in files if item.lfs]
    for item in shards:
        entry = mirror_files.get(item.rfilename, {})
        if entry.get("Sha256") != item.lfs.sha256 or entry.get("Size") != item.size:
            raise RuntimeError(f"Mirror differs from pinned revision: {item.rfilename}")

    manifest = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        downloads = workers.map(download_shard, shards)
        for item in files:
            if not item.lfs:
                path = Path(hf_hub_download(REPO, item.rfilename, revision=REVISION, local_dir=MODEL, token=False))
                manifest[item.rfilename] = verify(item, path)
                print(f"Verified {item.rfilename}: {item.size:,} bytes", flush=True)
        manifest.update(downloads)

    text = "".join(f"{manifest[filename]}  {filename}\n" for filename in sorted(manifest))
    (MODEL / "SHA256SUMS.txt").write_text(text, encoding="utf-8")
    print(f"Verified {len(manifest)} files, {sum(item.size for item in files):,} bytes at {MODEL}", flush=True)


if __name__ == "__main__":
    main()

