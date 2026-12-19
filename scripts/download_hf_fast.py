"""Resumable multi-chunk HTTP Range downloader for large HuggingFace safetensors over flaky proxies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import sys
import time

import requests


def download_chunked(url: str, dest: Path, chunk_mb: int = 32, workers: int = 3, max_retries: int = 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_dir = dest.parent / f".{dest.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    # Resolve total file size once (fresh redirects per attempt avoid expired presigned URLs)
    sess = requests.Session()
    head = sess.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    total_bytes = int(head.headers["Content-Length"])
    chunk_bytes = chunk_mb * 1024 * 1024
    num_chunks = math.ceil(total_bytes / chunk_bytes)
    existing = sum(1 for i in range(num_chunks) if (part_dir / f"part_{i:04d}.bin").exists())
    print(
        f"Downloading {dest.name}: {total_bytes / (1024**2):.1f} MiB in {num_chunks} chunks "
        f"({existing}/{num_chunks} already cached, {workers} threads)",
        flush=True,
    )

    t_start = time.time()

    def _fetch(idx: int) -> tuple[int, int]:
        start = idx * chunk_bytes
        end = min(total_bytes - 1, start + chunk_bytes - 1)
        expected = end - start + 1
        pfile = part_dir / f"part_{idx:04d}.bin"
        if pfile.exists() and pfile.stat().st_size == expected:
            return idx, expected

        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    allow_redirects=True,
                    stream=True,
                    timeout=(20, 60),
                )
                r.raise_for_status()
                tmp = part_dir / f"part_{idx:04d}.tmp"
                written = 0
                with tmp.open("wb") as f:
                    for blk in r.iter_content(chunk_size=512 * 1024):
                        if blk:
                            f.write(blk)
                            written += len(blk)
                if written == expected:
                    tmp.replace(pfile)
                    return idx, expected
                print(f"  [chunk {idx}] short read {written}/{expected}, retrying ({attempt}/{max_retries})", flush=True)
            except Exception as e:
                print(f"  [chunk {idx}] err ({attempt}/{max_retries}): {type(e).__name__}", flush=True)
                time.sleep(min(8, 1 + attempt))
        raise RuntimeError(f"Chunk {idx} failed after {max_retries} attempts")

    done_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch, i) for i in range(num_chunks)]
        for fut in as_completed(futs):
            idx, sz = fut.result()
            done_bytes += sz
            elapsed = max(0.1, time.time() - t_start)
            mb_s = (done_bytes / (1024**2)) / elapsed
            pct = 100.0 * done_bytes / total_bytes
            print(f"  Progress: {done_bytes / (1024**2):6.1f} / {total_bytes / (1024**2):.1f} MiB ({pct:5.1f}%) | avg {mb_s:.2f} MiB/s", flush=True)

    print("Assembling final file...", flush=True)
    with dest.open("wb") as out:
        for i in range(num_chunks):
            pfile = part_dir / f"part_{i:04d}.bin"
            out.write(pfile.read_bytes())
            pfile.unlink()
    part_dir.rmdir()
    assert dest.stat().st_size == total_bytes, f"Size mismatch: {dest.stat().st_size} != {total_bytes}"
    print(f"DONE: {dest} ({total_bytes / (1024**2):.1f} MiB) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    download_chunked(sys.argv[1], Path(sys.argv[2]))
