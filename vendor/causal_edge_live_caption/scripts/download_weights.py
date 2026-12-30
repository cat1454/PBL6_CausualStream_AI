"""Download Live v2 from GitHub Releases or legacy checkpoints from Google Drive."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1F1C_---ODC6z5p2XAnBWNUg7EdZsgNeN?usp=sharing"

WEIGHTS: list[dict[str, str | float]] = [
    {
        "key": "c1_person_gpt2",
        "preset": "live",
        "drive_name": "c1_person_gpt2_best.pt",
        "rel_path": "output/pt_n4/c1_person_gpt2/best.pt",
        "mb": 77.00,
        "drive_id": "1xBIF8wf_HLj1UiS2gwxt6-oXRXTmNCzu",
        "sha256": "dff36886319237fb907f94050fc3f599a93d9ba600b11f66a56eab7ba03ebfd0",
    },
    {
        "key": "c1_uca_gpt2",
        "preset": "uca",
        "drive_name": "c1_uca_gpt2_best.pt",
        "rel_path": "output/pt_uca/official_test/c1_uca_gpt2_best.pt",
        "mb": 74.02,
        "drive_id": "1pDpYDZcAxFuXi-NIHzglkquNUoo7BZZp",
        "sha256": "f3a4a2484255a4841c0a82aea78dd9bc7140dbeb7997a5b31a7517e70aab4cbf",
    },
    {
        "key": "c1_activitynet",
        "preset": "live",
        "drive_name": "c1_activitynet_main_s22_best.pt",
        "rel_path": "output/pt_c1/main_s22/best.pt",
        "mb": 122.39,
        "drive_id": "1V158-6Ia-V30RyLHIW8-Kv9MHOWWHS8Q",
        "sha256": "cdf29af4229ea600a740f13643e3116d5b5aff1578d05915a802ca38aa0b4c7f",
    },
    {
        "key": "c1_youcook2",
        "preset": "bench",
        "drive_name": "c1_youcook2_main_best.pt",
        "rel_path": "output/pt_c1/e7_youcook2_main/best.pt",
        "mb": 120.39,
        "drive_id": "1P2yeFTnboeAbgM7e_fzfnmOPHh65aDrz",
        "sha256": "3373c424ca020b95f73da573275f787e50d7c9d8787e28e818d6b7348dc3420a",
    },
    {
        "key": "r1_app",
        "preset": "live",
        "drive_name": "r1a_app_temporal_causal.pt",
        "rel_path": "output/pt_n1_part_a/r1a_app_temporal_causal.pt",
        "mb": 33.76,
        "drive_id": "1ENhFyUo4pawTQPjyZr9BRovoQoUST_L3",
        "sha256": "90a7052b50854dda12d9b8f202d86a72756b9c1529a5278f1a8f5a7a2e0b5a89",
    },
    {
        "key": "r1_traj",
        "preset": "live",
        "drive_name": "r1a_traj_only_ema.pt",
        "rel_path": "output/pt_n1_part_a/r1a_traj_only_ema.pt",
        "mb": 26.23,
        "drive_id": "1IBznIZCKxG9bxy6j-sT4LI4JZSAXU05U",
        "sha256": "99f31718d2f6df8ff48171a45fb29695163962ce52576a55676f40f527286aa2",
    },
    {
        "key": "r2",
        "preset": "live",
        "drive_name": "r2_late_gated_det.pt",
        "rel_path": "output/pt_n2/r2_late_gated_det.pt",
        "mb": 23.55,
        "drive_id": "1LrEOYVsjo2o3pw6HhYdujWgKP7VNdZ4o",
        "sha256": "4d4ee3983321c353947517d68af7c5c47b811d19595df4d7bd8ca2d471973e27",
    },
    {
        "key": "r3",
        "preset": "live",
        "drive_name": "r3_causal_temporal_det.pt",
        "rel_path": "output/pt_n2/r3_causal_temporal_det.pt",
        "mb": 19.66,
        "drive_id": "1pQvRnKTRoneNu1Q6bwxfhPqZNUp7xHiH",
        "sha256": "78cd17ecc12ce94b0f0a14049f6ab149ae8dba9b7a852b1b6d420e0addbc5c75",
    },
    {
        "key": "r4",
        "preset": "live",
        "drive_name": "r4_causal_trained.pt",
        "rel_path": "output/pt_n3/r4_causal_trained.pt",
        "mb": 6.91,
        "drive_id": "1EiccFUKbY59B_WfTPi_Js-b4byLyisJ6",
        "sha256": "e85c14585d0e94aeb90fbb9b3d90dfe9ce586984b01a2040475df1c6c4c21b52",
    },
    {
        "key": "c2",
        "preset": "live",
        "drive_name": "c2_event_captioner.pt",
        "rel_path": "output/pt_stage3/c2_event_captioner.pt",
        "mb": 3.55,
        "drive_id": "1kO0zrP64DxtooZNX5HAULo0m22wkNgUe",
        "sha256": "bedd28ee7aae0096db7265fff07f9d02b2e0233e1dc547156abd52714eca5893",
    },
    {
        "key": "c1_person_scratch_bpe",
        "preset": "ablation",
        "drive_name": "c1_person_scratch_bpe_best.pt",
        "rel_path": "output/pt_n4/c1_person/best.pt",
        "mb": 23.45,
        "drive_id": "11TNL3RXPXXzx4qYuf8_y7Y9B6DCJMK-a",
        "sha256": "6ace226a81d7c0310797ac95b6050248e81e10a670269c118676f39b895916cd",
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


RELEASE_URL = "https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0"
LIVE_DIRS = {
    "r1_v3_scene4d_dev_winner.pt": "pt_scene_memory_full",
    "r2_late_gated_det.pt": "pt_n2",
    "r3_causal_temporal_det.pt": "pt_n2",
    "r4_v2_causal_trained.pt": "pt_r4_v2",
    "A_gru_s42_lr0.5_f1_T2.pt": "pt_c1_refined/kaggle_out/out",
    "c2_event_captioner.pt": "pt_stage3",
}


def checkpoints(preset: str):
    seen = set()
    if preset in ("live", "all"):
        manifest = Path(__file__).with_name("SHA256SUMS.txt")
        hashes = {name: digest for digest, name in
                  (line.split() for line in manifest.read_text(encoding="ascii").splitlines())}
        if hashes.keys() != LIVE_DIRS.keys():
            raise ValueError("Live v2 checksum manifest does not match the checkpoint list")
        for name, folder in LIVE_DIRS.items():
            rel = f"output/{folder}/{name}"
            seen.add(rel)
            yield rel, hashes[name], f"{RELEASE_URL}/{name}", False
    if preset == "live":
        return
    for w in WEIGHTS:
        rel = str(w["rel_path"])
        if rel not in seen and (preset in ("legacy", "all") or w["preset"] == preset.removeprefix("legacy-")):
            yield rel, str(w["sha256"]), f"https://drive.google.com/uc?id={w['drive_id']}", True


def install(dst: Path, expected: str, url: str, drive: bool, verify_only: bool) -> None:
    if dst.is_file() and _sha256(dst) == expected:
        print(f"[OK] {dst}")
        return
    if verify_only:
        raise ValueError(f"Missing or incorrect SHA-256: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DL] {url} -> {dst}", flush=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        partial = Path(tmp) / dst.name
        if drive:
            try:
                import gdown
            except ImportError as exc:
                raise SystemExit("Install gdown for Google Drive presets: pip install gdown") from exc
            if not gdown.download(url, str(partial), quiet=False):
                raise OSError(f"Google Drive download failed: {url}")
        else:
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        got = _sha256(partial)
        if got != expected:
            raise ValueError(f"SHA-256 mismatch for {dst}: expected {expected}, got {got}")
        partial.replace(dst)
        print(f"[OK] {got}  {dst.name}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=("live", "legacy-live", "legacy", "uca", "bench", "all"), default="live")
    ap.add_argument("--verify-only", action="store_true", help="Check local files without downloading")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                    help="Repository root containing output/")
    args = ap.parse_args()
    try:
        for rel, digest, url, drive in checkpoints(args.preset):
            install(args.root / rel, digest, url, drive, args.verify_only)
    except (OSError, ValueError) as exc:
        ap.exit(1, f"Error: {exc}\n")
    print("All requested checkpoints verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
