"""Resumable downloader and local CPU-first quantizer for Pi0.5 LIBERO on 8GB GPUs.

Default workflow (`--mode lerobot-quant`, compatible with EdgeVLA-Bench + MuJoCo LIBERO):
  1. Downloads `lerobot/pi05_libero_finetuned` (6.96 GiB BF16) using 32 MiB HTTP Range chunks
     (auto-resumes on interruption and avoids ~300 MB proxy TCP drops).
  2. Downloads the PaliGemma tokenizer (~20 MB) locally so subsequent evaluation runs 100% offline.
  3. Quantizes on CPU (avoiding 8GB GPU OOM) into compact checkpoints under
     `checkpoints/pi05_libero_<quant_plan>/` (~3.6 GB INT8, ~2.5 GB mixed, ~2.0 GB INT4).
  4. Optionally verifies CUDA load on RTX 4060 and deletes the raw 6.96 GiB BF16 file (`--delete-raw`).

Also supports downloading pre-quantized community checkpoints directly (`--mode community-w4a4-res8`,
`--mode community-w8a8`, `--mode community-gguf`) if you want to inspect third-party formats.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional

import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

LEROBOT_PI05_REPO = "lerobot/pi05_libero_finetuned"
PALIGEMMA_TOKENIZER_REPO = "google/paligemma-3b-pt-224"

COMMUNITY_REPOS: Dict[str, Dict[str, str]] = {
    "community-w4a4-res8": {
        "repo_id": "vrfai/pi05-libero-w4a4-res8",
        "note": "FoldQuantVLA W4A4 (o_proj/down_proj at 8-bit, ~3.8 GB; requires FoldQuantVLA runtime)",
    },
    "community-w8a8": {
        "repo_id": "fatdove/pi05-libero-w8a8",
        "note": "BitBLAS W8A8 (~4.9 GB; requires Linux BitBLAS CUDA kernels)",
    },
    "community-gguf": {
        "repo_id": "vrfai/pi05-libero-gguf",
        "note": "GGUF conversion for vla.cpp C++ runtime",
    },
}

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def _resolve_hf_token(cli_token: Optional[str]) -> Optional[str]:
    if cli_token:
        return cli_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        txt = token_file.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


def _build_session(proxy: Optional[str], hf_token: Optional[str]) -> requests.Session:
    sess = requests.Session()
    if proxy:
        sess.proxies = {"http": proxy, "https": proxy}
    if hf_token:
        sess.headers["Authorization"] = f"Bearer {hf_token}"
    sess.headers["User-Agent"] = "EdgeVLA-Bench-Downloader/1.0"
    return sess


def download_file_chunked(
    url: str,
    dest: Path,
    proxy: Optional[str] = None,
    hf_token: Optional[str] = None,
    chunk_mb: int = 32,
    workers: int = 3,
    max_retries: int = 25,
) -> bool:
    """Resumable HTTP Range chunk downloader resilient to proxy disconnects."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers: Dict[str, str] = {"User-Agent": "EdgeVLA-Bench-Downloader/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    proxies = {"http": proxy, "https": proxy} if proxy else None

    head = requests.head(url, headers=headers, proxies=proxies, allow_redirects=True, timeout=30)
    if head.status_code in (401, 403):
        print(f"  [AUTH REQUIRED] HTTP {head.status_code} for {url}", flush=True)
        return False
    if head.status_code == 404:
        return False
    head.raise_for_status()

    total_bytes = int(head.headers.get("Content-Length", "0"))
    if dest.is_file() and total_bytes > 0 and dest.stat().st_size == total_bytes:
        print(f"  [SKIP] {dest.name} already complete ({total_bytes / (1024**2):.2f} MiB)", flush=True)
        return True

    # Small files (< chunk_mb): single request with retry
    if total_bytes == 0 or total_bytes <= chunk_mb * 1024 * 1024:
        if dest.is_file() and dest.stat().st_size > 0 and total_bytes == 0:
            print(f"  [SKIP] {dest.name} already present ({dest.stat().st_size} bytes)", flush=True)
            return True
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(url, headers=headers, proxies=proxies, allow_redirects=True, stream=True, timeout=(20, 60))
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with tmp.open("wb") as f:
                    for blk in r.iter_content(chunk_size=512 * 1024):
                        if blk:
                            f.write(blk)
                if total_bytes == 0 or tmp.stat().st_size == total_bytes:
                    tmp.replace(dest)
                    print(f"  [OK] {dest.name} ({dest.stat().st_size / (1024**2):.2f} MiB)", flush=True)
                    return True
            except Exception as e:
                print(f"  [{dest.name}] retry {attempt}/{max_retries}: {type(e).__name__}", flush=True)
                time.sleep(min(8, attempt))
        raise RuntimeError(f"Failed downloading {url}")

    # Large file: 32 MiB resumable chunks
    part_dir = dest.parent / f".{dest.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = chunk_mb * 1024 * 1024
    num_chunks = math.ceil(total_bytes / chunk_bytes)
    cached = sum(
        1
        for i in range(num_chunks)
        if (part_dir / f"part_{i:04d}.bin").is_file()
        and (part_dir / f"part_{i:04d}.bin").stat().st_size
        == min(total_bytes - 1, (i + 1) * chunk_bytes - 1) - (i * chunk_bytes) + 1
    )
    print(
        f"  Downloading {dest.name}: {total_bytes / (1024**3):.2f} GiB in {num_chunks} chunks "
        f"({cached}/{num_chunks} cached, {workers} threads)",
        flush=True,
    )
    t_start = time.time()

    def _fetch(idx: int) -> tuple[int, int, bool]:
        start = idx * chunk_bytes
        end = min(total_bytes - 1, start + chunk_bytes - 1)
        expected = end - start + 1
        pfile = part_dir / f"part_{idx:04d}.bin"
        if pfile.is_file() and pfile.stat().st_size == expected:
            return idx, expected, True

        req_headers = dict(headers)
        req_headers["Range"] = f"bytes={start}-{end}"
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.get(
                    url,
                    headers=req_headers,
                    proxies=proxies,
                    allow_redirects=True,
                    stream=True,
                    timeout=(20, 75),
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
                    return idx, expected, False
                print(f"    [chunk {idx}] short {written}/{expected}, retry {attempt}/{max_retries}", flush=True)
            except Exception as e:
                print(f"    [chunk {idx}] {type(e).__name__}, retry {attempt}/{max_retries}", flush=True)
                time.sleep(min(10, 1 + attempt))
        raise RuntimeError(f"Chunk {idx} failed after {max_retries} attempts")

    done_bytes = 0
    net_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch, i) for i in range(num_chunks)]
        for fut in as_completed(futs):
            _idx, sz, was_cached = fut.result()
            done_bytes += sz
            if not was_cached:
                net_bytes += sz
            elapsed = max(0.1, time.time() - t_start)
            speed_mbs = (net_bytes / (1024**2)) / elapsed if net_bytes > 0 else 0.0
            remain_mb = max(0.0, (total_bytes - done_bytes) / (1024**2))
            eta_min = (remain_mb / speed_mbs / 60.0) if speed_mbs > 0.05 else 0.0
            pct = 100.0 * done_bytes / total_bytes
            print(
                f"    {done_bytes / (1024**3):5.2f} / {total_bytes / (1024**3):.2f} GiB ({pct:5.1f}%) "
                f"| net {speed_mbs:4.2f} MiB/s | ETA ~{eta_min:4.1f} min",
                flush=True,
            )

    print(f"  Assembling {dest.name}...", flush=True)
    tmp_final = dest.with_suffix(dest.suffix + ".assembling")
    with tmp_final.open("wb") as out:
        for i in range(num_chunks):
            pfile = part_dir / f"part_{i:04d}.bin"
            with pfile.open("rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
            pfile.unlink()
    tmp_final.replace(dest)
    try:
        part_dir.rmdir()
    except OSError:
        pass
    assert dest.stat().st_size == total_bytes, f"Size mismatch: {dest.stat().st_size} != {total_bytes}"
    print(f"  [DONE] {dest} ({total_bytes / (1024**3):.2f} GiB)", flush=True)
    return True


def list_hf_repo_files(repo_id: str, proxy: Optional[str], hf_token: Optional[str]) -> List[str]:
    sess = _build_session(proxy, hf_token)
    r = sess.get(f"https://huggingface.co/api/models/{repo_id}", timeout=30)
    r.raise_for_status()
    data = r.json()
    return [s["rfilename"] for s in data.get("siblings", []) if not s["rfilename"].startswith(".")]


def download_tokenizer(
    tokenizer_repo: str,
    dest_dir: Path,
    proxy: Optional[str],
    hf_token: Optional[str],
) -> bool:
    print(f"\n[Tokenizer] Fetching PaliGemma tokenizer from {tokenizer_repo} -> {dest_dir}", flush=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    ok_any = False
    for fname in TOKENIZER_FILES:
        url = f"https://huggingface.co/{tokenizer_repo}/resolve/main/{fname}"
        ok = download_file_chunked(url, dest_dir / fname, proxy=proxy, hf_token=hf_token, workers=1)
        ok_any = ok_any or ok
    if not (dest_dir / "tokenizer.json").is_file() and not (dest_dir / "tokenizer.model").is_file():
        print(
            "\n  [!] 未能下载 PaliGemma 分词器（google/paligemma-3b-pt-224 为 gated 仓库）。\n"
            "      解决步骤（只需 1 分钟）：\n"
            "      1. 浏览器打开 https://huggingface.co/google/paligemma-3b-pt-224 点击同意许可\n"
            "      2. 在 https://huggingface.co/settings/tokens 创建一个 Read Token\n"
            "      3. 重新运行本脚本并附带 --hf-token hf_你的token（或先执行 hf auth login）\n"
            "         已下载好的权重分片会自动跳过，不会重复下载！",
            flush=True,
        )
        return False
    return True


def rewrite_preprocessor_tokenizer_path(src_dir: Path, dst_dir: Path, local_tok_dir: Path) -> None:
    """Copy processor configs/stats and point tokenizer_name to the local offline tokenizer directory."""
    for item in src_dir.iterdir():
        if item.name in ("model.safetensors", "tokenizer") or item.name.startswith("."):
            continue
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)

    if local_tok_dir.is_dir() and any(local_tok_dir.iterdir()):
        dst_tok = dst_dir / "tokenizer"
        if dst_tok.exists():
            shutil.rmtree(dst_tok)
        shutil.copytree(local_tok_dir, dst_tok)

        pre_json = dst_dir / "policy_preprocessor.json"
        if pre_json.is_file():
            cfg = json.loads(pre_json.read_text(encoding="utf-8"))
            for step in cfg.get("steps", []):
                if step.get("registry_name") == "tokenizer_processor":
                    step.setdefault("config", {})["tokenizer_name"] = str(dst_tok)
            # Use ensure_ascii=True so LeRobot's open(config_path) without encoding="utf-8"
            # reads Chinese directory paths cleanly under Windows GBK locale.
            pre_json.write_text(json.dumps(cfg, indent=2, ensure_ascii=True), encoding="utf-8")


def quantize_and_export_pi05(
    raw_dir: Path,
    quant_plans: List[str],
    out_root: Path,
    verify_cuda: bool = True,
) -> List[Path]:
    """Load raw BF16 PI05Policy on CPU, quantize per plan, and export compact checkpoints."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig  # type: ignore
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # type: ignore

    from edgevla_bench.quant import (
        PRESET_QUANT_PLANS,
        apply_quantization,
        load_prequantized_weights,
        save_quantized_weights,
    )
    from edgevla_bench.sim.policy_adapter import load_pi05_safetensors_streaming

    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    exported_dirs: List[Path] = []
    raw_safetensors = raw_dir / "model.safetensors"
    if not raw_safetensors.is_file():
        raise FileNotFoundError(f"Missing raw weights: {raw_safetensors}")

    for plan_name in quant_plans:
        if plan_name not in PRESET_QUANT_PLANS:
            raise ValueError(f"Unknown quant plan '{plan_name}'. Choices: {sorted(PRESET_QUANT_PLANS.keys())}")
        plan = PRESET_QUANT_PLANS[plan_name]
        out_dir = out_root / f"pi05_libero_{plan_name}"
        print(f"\n[Quantize CPU-first] Plan='{plan_name}' -> {out_dir}", flush=True)

        cfg = PreTrainedConfig.from_pretrained(str(raw_dir))
        if hasattr(cfg, "load_vlm_weights"):
            cfg.load_vlm_weights = False
        if hasattr(cfg, "compile_model"):
            cfg.compile_model = False
        cfg.device = "cpu"

        t0 = time.time()
        policy = PI05Policy(cfg)
        load_info = load_pi05_safetensors_streaming(policy, raw_safetensors)
        print(
            f"  [Verified Weights] Loaded {load_info['loaded_tensors']} tensors "
            f"(restored tied: {len(load_info['tied_restored'])}) in {time.time() - t0:.1f}s",
            flush=True,
        )
        policy = policy.to(dtype=compute_dtype)
        report = apply_quantization(policy, plan, compute_dtype=compute_dtype)
        print(
            f"  Quantized in {time.time() - t0:.1f}s: {report.before_mb:.1f} MB -> {report.after_mb:.1f} MB "
            f"({report.compression_ratio:.2f}x) | layers={report.layers_quantized}",
            flush=True,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        rewrite_preprocessor_tokenizer_path(raw_dir, out_dir, raw_dir / "tokenizer")
        saved = save_quantized_weights(
            policy,
            plan=plan,
            report=report,
            save_dir=out_dir,
            extra_meta={"source_repo": LEROBOT_PI05_REPO, "compute_dtype": str(compute_dtype)},
        )
        file_gb = Path(saved["state_path"]).stat().st_size / (1024**3)
        print(f"  Saved compact checkpoint: {saved['state_path']} ({file_gb:.2f} GiB)", flush=True)

        del policy
        gc.collect()

        if verify_cuda and torch.cuda.is_available():
            print("  [Verify CUDA] Reloading compact checkpoint directly onto RTX 4060...", flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            skel = PI05Policy(cfg)
            load_prequantized_weights(skel, plan, out_dir, device=torch.device("cuda"), compute_dtype=compute_dtype)
            alloc_mb = torch.cuda.memory_allocated() / (1024**2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
            print(f"  [CUDA OK] Loaded on {torch.cuda.get_device_name(0)}: allocated={alloc_mb:.1f} MB, peak={peak_mb:.1f} MB", flush=True)
            del skel
            gc.collect()
            torch.cuda.empty_cache()

        exported_dirs.append(out_dir)

    return exported_dirs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resumable downloader and local CPU-first quantizer for Pi0.5 LIBERO (8GB GPU ready).",
    )
    parser.add_argument(
        "--mode",
        choices=["lerobot-quant", *COMMUNITY_REPOS.keys()],
        default="lerobot-quant",
        help="lerobot-quant (default, native MuJoCo/EdgeVLA-Bench) or direct community pre-quantized repo",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=LEROBOT_PI05_REPO,
        help="Upstream LeRobot Pi0.5 repo when --mode=lerobot-quant (default: lerobot/pi05_libero_finetuned)",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="int8_wo_all,mixed_vit16_vlm4_act8",
        help="Comma-separated quantization plan(s) to export, e.g. int8_wo_all,mixed_vit16_vlm4_act8,int4_wo_all",
    )
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token for gated PaliGemma tokenizer")
    parser.add_argument("--tokenizer-repo", type=str, default=PALIGEMMA_TOKENIZER_REPO)
    parser.add_argument("--proxy", type=str, default=None, help="Optional HTTP proxy override, e.g. http://127.0.0.1:<port>")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent 32 MiB chunk threads (default: 3)")
    parser.add_argument("--chunk-mb", type=int, default=32, help="Chunk size in MiB (default: 32)")
    parser.add_argument("--out-root", type=str, default=str(DEFAULT_CHECKPOINTS_DIR))
    parser.add_argument("--skip-quant", action="store_true", help="Only download raw weights + tokenizer without quantizing")
    parser.add_argument(
        "--quant-only",
        action="store_true",
        help="Skip network download and quantize already-downloaded checkpoints/pi05_libero offline",
    )
    parser.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="Only download PaliGemma tokenizer and wire it into existing pi05_libero* checkpoints",
    )
    parser.add_argument("--no-verify-cuda", action="store_true", help="Skip CUDA reload check after exporting")
    parser.add_argument(
        "--delete-raw",
        action="store_true",
        help="Delete the 6.96 GiB raw BF16 model.safetensors after quantized export succeeds",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    hf_token = _resolve_hf_token(args.hf_token)

    # --- Community pre-quantized direct download mode ---
    if args.mode != "lerobot-quant":
        info = COMMUNITY_REPOS[args.mode]
        repo_id = info["repo_id"]
        dest_dir = out_root / args.mode
        print(f"=== Direct Community Pre-Quantized Download: {repo_id} ===", flush=True)
        print(f"Note: {info['note']}", flush=True)
        files = list_hf_repo_files(repo_id, args.proxy, hf_token)
        for fname in files:
            url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"
            download_file_chunked(
                url,
                dest_dir / fname,
                proxy=args.proxy,
                hf_token=hf_token,
                chunk_mb=args.chunk_mb,
                workers=args.workers,
            )
        print(f"\nAll files saved to: {dest_dir}", flush=True)
        return 0

    # --- Default LeRobot Pi0.5 download + CPU-first quantize & export mode ---
    raw_dir = out_root / "pi05_libero"

    if args.tokenizer_only:
        print(f"=== [Tokenizer-Only] Downloading PaliGemma Tokenizer ({args.tokenizer_repo}) ===", flush=True)
        tok_ok = download_tokenizer(args.tokenizer_repo, raw_dir / "tokenizer", args.proxy, hf_token)
        if not tok_ok:
            return 1
        patched = []
        for cand in sorted(out_root.glob("pi05_libero_*")):
            if cand.is_dir() and (cand / "quantized_state.pt").is_file():
                rewrite_preprocessor_tokenizer_path(raw_dir, cand, raw_dir / "tokenizer")
                patched.append(cand)
        print(f"Wired offline tokenizer into {len(patched)} quantized checkpoint(s):", flush=True)
        for p in patched:
            print(f"  - {p}", flush=True)
        return 0

    tok_ok = (raw_dir / "tokenizer" / "tokenizer.json").is_file() or (raw_dir / "tokenizer" / "tokenizer.model").is_file()
    if not args.quant_only:
        print(f"=== [1/3] Downloading {args.repo} -> {raw_dir} ===", flush=True)
        files = list_hf_repo_files(args.repo, args.proxy, hf_token)
        # Download small config/processor files first, large model.safetensors last
        files.sort(key=lambda x: (1 if x.endswith("model.safetensors") else 0, x))
        for fname in files:
            url = f"https://huggingface.co/{args.repo}/resolve/main/{fname}"
            ok = download_file_chunked(
                url,
                raw_dir / fname,
                proxy=args.proxy,
                hf_token=hf_token,
                chunk_mb=args.chunk_mb,
                workers=args.workers,
            )
            if not ok:
                print(f"ERROR: Could not download {fname} from {args.repo}", file=sys.stderr)
                return 1

        print(f"\n=== [2/3] Downloading PaliGemma Tokenizer ({args.tokenizer_repo}) ===", flush=True)
        tok_ok = download_tokenizer(args.tokenizer_repo, raw_dir / "tokenizer", args.proxy, hf_token)
    else:
        print(f"=== [--quant-only] Using existing raw checkpoint at {raw_dir} ===", flush=True)

    if args.skip_quant:
        print("\n[--skip-quant] Download complete. Skipping local quantization.", flush=True)
        return 0

    quant_plans = [p.strip() for p in args.quant.split(",") if p.strip()]
    print(f"\n=== [3/3] CPU-first Quantization & Compact Export: {quant_plans} ===", flush=True)
    if len(quant_plans) > 1:
        # Run each quantization plan in a clean subprocess so Windows releases the ~7 GB CPU commit
        # cleanly between plans and never hits os error 1455 (pagefile exhausted).
        import subprocess

        exported: List[Path] = []
        for pname in quant_plans:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--quant-only",
                "--quant",
                pname,
                "--out-root",
                str(out_root),
            ]
            if args.no_verify_cuda:
                cmd.append("--no-verify-cuda")
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc
            exported.append(out_root / f"pi05_libero_{pname}")
    else:
        exported = quantize_and_export_pi05(
            raw_dir=raw_dir,
            quant_plans=quant_plans,
            out_root=out_root,
            verify_cuda=not args.no_verify_cuda,
        )

    if args.delete_raw and exported:
        raw_weights = raw_dir / "model.safetensors"
        if raw_weights.is_file():
            raw_weights.unlink()
            print(f"\n[--delete-raw] Removed raw 6.96 GiB weights: {raw_weights}", flush=True)

    print("\n================ ALL DONE ================", flush=True)
    for d in exported:
        qname = d.name.replace("pi05_libero_", "")
        print(f"  Exported: {d}", flush=True)
        print(
            f"  Run MuJoCo test:\n"
            f'    $env:HF_HUB_OFFLINE="1"; .\\.venv\\Scripts\\edgevla.exe sim-bench '
            f"--model pi05_libero --quant {qname} --suite libero_spatial --task-ids 0 --episodes 2 "
            f"--scheduler async_naive --gif-dir results\\pi05_gifs --out results\\pi05_{qname}.json",
            flush=True,
        )
    if not tok_ok:
        print("\n[Reminder] 运行 MuJoCo 闭环前请按上方提示补齐 PaliGemma tokenizer（再重新运行本脚本即可，已下载权重不会重下）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
