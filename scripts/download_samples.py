"""
Download sample audio and video datasets for ProofyX testing.

Creates the same structure as the image datasets:
    data/samples/<dataset_name>/fake/
    data/samples/<dataset_name>/real/

Usage:
    python scripts/download_samples.py          # download both audio + video
    python scripts/download_samples.py --audio   # audio only
    python scripts/download_samples.py --video   # video only
    python scripts/download_samples.py -n 30     # 30 samples per class (default: 50)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import numpy as np

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


# ──────────────────────────────────────────────
# Audio: garystafford/deepfake-audio-detection
# 933 real + 933 fake, ~574MB total
# We stream N per class to keep it small
# ──────────────────────────────────────────────

def download_audio(n_per_class: int = 50) -> None:
    from datasets import load_dataset

    dataset_name = "garystafford_deepfake_audio_detection"
    out_dir = SAMPLES_DIR / dataset_name
    fake_dir = out_dir / "fake"
    real_dir = out_dir / "real"

    # Skip if already downloaded
    existing_fake = len(list(fake_dir.glob("*.wav"))) if fake_dir.exists() else 0
    existing_real = len(list(real_dir.glob("*.wav"))) if real_dir.exists() else 0
    if existing_fake >= n_per_class and existing_real >= n_per_class:
        print(f"[audio] Already have {existing_fake} fake + {existing_real} real — skipping")
        return

    fake_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    print("[audio] Downloading from garystafford/deepfake-audio-detection (streaming)...")
    print(f"[audio] Target: {n_per_class} fake + {n_per_class} real samples")

    ds = load_dataset(
        "garystafford/deepfake-audio-detection",
        split="train",
        streaming=True,
    )

    fake_count = 0
    real_count = 0

    for sample in ds:
        if fake_count >= n_per_class and real_count >= n_per_class:
            break

        label = sample["label"]  # 0 = real, 1 = fake
        audio = sample["audio"]
        array = np.array(audio["array"], dtype=np.float32)
        sr = audio["sampling_rate"]

        if label == 1 and fake_count < n_per_class:
            out_path = fake_dir / f"fake_{fake_count:04d}.wav"
            sf.write(str(out_path), array, sr)
            fake_count += 1
            if fake_count % 10 == 0:
                print(f"  fake: {fake_count}/{n_per_class}")
        elif label == 0 and real_count < n_per_class:
            out_path = real_dir / f"real_{real_count:04d}.wav"
            sf.write(str(out_path), array, sr)
            real_count += 1
            if real_count % 10 == 0:
                print(f"  real: {real_count}/{n_per_class}")

    print(f"[audio] Done: {fake_count} fake + {real_count} real -> {out_dir}")


# ──────────────────────────────────────────────
# Video: Generated from test clips using OpenCV
# Creates short clips with face manipulations
# simulated via image transforms (for testing only)
# ──────────────────────────────────────────────

def _generate_video_clip(
    frames: list[np.ndarray],
    out_path: str,
    fps: float = 30.0,
) -> None:
    """Write a list of BGR numpy frames to an MP4 file."""
    import cv2

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for frame in frames:
        writer.write(frame)
    writer.release()


def _read_video_frames(video_path: str, max_frames: int = 300) -> tuple[list[np.ndarray], float]:
    """Read frames from a video file."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def _apply_fake_transform(frames: list[np.ndarray], variant: int) -> list[np.ndarray]:
    """Apply various transforms to simulate deepfake artifacts (for test data only).

    These are NOT real deepfakes — they're visual distortions that help
    verify the pipeline processes video files correctly.
    """
    import cv2

    out = []
    for i, frame in enumerate(frames):
        f = frame.copy()
        if variant == 0:
            # Slight color shift + blur (simulates face swap blending)
            f = cv2.GaussianBlur(f, (3, 3), 0)
            f[:, :, 0] = np.clip(f[:, :, 0].astype(np.int16) + 8, 0, 255).astype(np.uint8)
        elif variant == 1:
            # JPEG compression artifacts
            _, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 25])
            f = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        elif variant == 2:
            # Temporal flicker (alternating brightness)
            if i % 3 == 0:
                f = cv2.convertScaleAbs(f, alpha=1.15, beta=10)
        elif variant == 3:
            # Edge artifacts (sharpening + noise)
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            f = cv2.filter2D(f, -1, kernel)
            noise = np.random.randint(-5, 5, f.shape, dtype=np.int16)
            f = np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif variant == 4:
            # Color channel swap (simulates generation artifact)
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            f[:, :, 1] = np.clip(f[:, :, 1].astype(np.int16) - 5, 0, 255).astype(np.uint8)
            f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        out.append(f)
    return out


def download_video(n_per_class: int = 50) -> None:
    """Generate test video samples from existing test clips.

    Uses the 3 test videos already in data/samples/ as source material,
    then creates variations for fake/ (with transforms) and real/ (clean segments).
    """
    import cv2

    dataset_name = "ProofyX_video_test_samples"
    out_dir = SAMPLES_DIR / dataset_name
    fake_dir = out_dir / "fake"
    real_dir = out_dir / "real"

    existing_fake = len(list(fake_dir.glob("*.mp4"))) if fake_dir.exists() else 0
    existing_real = len(list(real_dir.glob("*.mp4"))) if real_dir.exists() else 0
    if existing_fake >= n_per_class and existing_real >= n_per_class:
        print(f"[video] Already have {existing_fake} fake + {existing_real} real — skipping")
        return

    fake_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    # Source videos
    source_videos = [
        SAMPLES_DIR / "test_video_real.mp4",
        SAMPLES_DIR / "test_video_fake.mp4",
        SAMPLES_DIR / "test_video.mp4",
    ]
    sources = [str(p) for p in source_videos if p.exists()]

    if not sources:
        print("[video] ERROR: No source videos found in data/samples/. Skipping video generation.")
        print("        Expected: test_video_real.mp4, test_video_fake.mp4, test_video.mp4")
        return

    print(f"[video] Generating from {len(sources)} source video(s)...")
    print(f"[video] Target: {n_per_class} fake + {n_per_class} real samples")

    # Read all source frames
    all_frames: list[tuple[list[np.ndarray], float]] = []
    for src in sources:
        frames, fps = _read_video_frames(src, max_frames=600)
        if frames:
            all_frames.append((frames, fps))
            print(f"  Read {len(frames)} frames from {Path(src).name}")

    if not all_frames:
        print("[video] ERROR: Could not read any frames from source videos.")
        return

    # Generate real clips (clean segments of 30-60 frames)
    real_count = 0
    clip_len = 45  # ~1.5 seconds at 30fps
    for src_idx, (frames, fps) in enumerate(all_frames):
        if real_count >= n_per_class:
            break
        n_clips = min(
            (len(frames) - clip_len) // (clip_len // 2),
            n_per_class - real_count,
        )
        for i in range(max(1, n_clips)):
            if real_count >= n_per_class:
                break
            start = i * (clip_len // 2)
            end = min(start + clip_len, len(frames))
            if end - start < 15:
                continue
            clip = frames[start:end]
            out_path = str(real_dir / f"real_{real_count:04d}.mp4")
            _generate_video_clip(clip, out_path, fps)
            real_count += 1

    # If we need more real clips, add slight variations (crop, resize)
    while real_count < n_per_class and all_frames:
        frames, fps = all_frames[real_count % len(all_frames)]
        start = (real_count * 7) % max(1, len(frames) - clip_len)
        clip = frames[start : start + clip_len]
        if len(clip) < 15:
            clip = frames[:clip_len]
        # Minor crop variation
        h, w = clip[0].shape[:2]
        crop_px = (real_count % 5) * 2
        cropped = [f[crop_px : h - crop_px, crop_px : w - crop_px] for f in clip]
        resized = [cv2.resize(f, (w, h)) for f in cropped]
        out_path = str(real_dir / f"real_{real_count:04d}.mp4")
        _generate_video_clip(resized, out_path, fps)
        real_count += 1

    # Generate fake clips (transformed segments)
    fake_count = 0
    for src_idx, (frames, fps) in enumerate(all_frames):
        if fake_count >= n_per_class:
            break
        n_clips = min(
            (len(frames) - clip_len) // (clip_len // 2),
            n_per_class - fake_count,
        )
        for i in range(max(1, n_clips)):
            if fake_count >= n_per_class:
                break
            start = i * (clip_len // 2)
            end = min(start + clip_len, len(frames))
            if end - start < 15:
                continue
            clip = frames[start:end]
            variant = fake_count % 5
            fake_clip = _apply_fake_transform(clip, variant)
            out_path = str(fake_dir / f"fake_{fake_count:04d}.mp4")
            _generate_video_clip(fake_clip, out_path, fps)
            fake_count += 1

    # Fill remaining with more variants
    while fake_count < n_per_class and all_frames:
        frames, fps = all_frames[fake_count % len(all_frames)]
        start = (fake_count * 11) % max(1, len(frames) - clip_len)
        clip = frames[start : start + clip_len]
        if len(clip) < 15:
            clip = frames[:clip_len]
        variant = fake_count % 5
        fake_clip = _apply_fake_transform(clip, variant)
        out_path = str(fake_dir / f"fake_{fake_count:04d}.mp4")
        _generate_video_clip(fake_clip, out_path, fps)
        fake_count += 1

    print(f"[video] Done: {fake_count} fake + {real_count} real -> {out_dir}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Download sample datasets for ProofyX")
    parser.add_argument("--audio", action="store_true", help="Download audio only")
    parser.add_argument("--video", action="store_true", help="Generate video only")
    parser.add_argument("-n", type=int, default=50, help="Samples per class (default: 50)")
    args = parser.parse_args()

    both = not args.audio and not args.video

    if both or args.audio:
        download_audio(args.n)

    if both or args.video:
        download_video(args.n)

    print("\nAll done! Sample directories:")
    for d in sorted(SAMPLES_DIR.iterdir()):
        if d.is_dir():
            fake_n = len(list((d / "fake").glob("*"))) if (d / "fake").exists() else 0
            real_n = len(list((d / "real").glob("*"))) if (d / "real").exists() else 0
            if fake_n or real_n:
                print(f"  {d.name}: {fake_n} fake, {real_n} real")


if __name__ == "__main__":
    main()
