#!/usr/bin/env bash
# Builds trimmed, audio-free web derivatives of the untouched abrar.mp4 source.
#   scripts/build_abrar_clips.sh [source.mp4]   (default: media-src/abrar/abrar.mp4)
# Output: public/media/proofyx/abrar/<name>_{1920,1280}w.mp4 (boomerang loops) and <name>_poster.jpg (first frame).
# Ranges come from docs/media/abrar-video-integration-brief.md (detected cuts, not storyboard times).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:-$ROOT/media-src/abrar/abrar.mp4}"
OUT="$ROOT/public/media/proofyx/abrar"
mkdir -p "$OUT"

# name start end
CLIPS=(
  "abrar_seq01_rings_0000-0240 0.00 2.40"
  "abrar_seq02_macro_0400-0780 4.00 7.80"
  "abrar_seq03_lens_0790-1175 7.90 11.75"
  "abrar_seq05_cutaway_1580-2000 15.80 20.00"
  "abrar_seq06_section_2370-2760 23.70 27.60"
)

# Forward pass kept near-lossless so the boomerang is built from clean frames.
forward() { # name start end
  ffmpeg -v error -y -i "$SRC" -ss "$2" -to "$3" -an -c:v libx264 -crf 12 -preset fast -pix_fmt yuv420p "$TMP/$1.mp4"
}

# Seamless loop: forward then reversed, dropping the repeated boundary frames (2N-2 frames, last frame == first).
boomerang() { # name width crf
  local frames
  frames=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$TMP/$1.mp4")
  ffmpeg -v error -y -i "$TMP/$1.mp4" -an -filter_complex \
    "[0:v]split[a][b];[b]reverse,trim=start_frame=1:end_frame=$((frames - 1)),setpts=PTS-STARTPTS[r];[a][r]concat=n=2:v=1,scale=$2:-2[v]" \
    -map "[v]" -c:v libx264 -crf "$3" -preset slow -pix_fmt yuv420p -movflags +faststart "$OUT/$1_$2w.mp4"
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for row in "${CLIPS[@]}"; do
  read -r name start end <<<"$row"
  forward "$name" "$start" "$end"
  boomerang "$name" 1920 24
  boomerang "$name" 1280 27
  ffmpeg -v error -y -i "$OUT/${name}_1920w.mp4" -frames:v 1 -q:v 3 "$OUT/${name}_poster.jpg"
done
ls -l "$OUT"
