"""
Convert all MP3s under this directory to 44100 Hz / stereo / 16-bit PCM WAV.

Output goes to:  downloads/wav/   (flat — all WAVs in one folder)

Usage:
    python convert_to_wav.py                   # convert everything
    python convert_to_wav.py --overwrite       # reconvert already-done files
    python convert_to_wav.py --out /some/path  # custom output directory
"""

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

DOWNLOADS_DIR = Path(__file__).parent.resolve()
DEFAULT_OUT   = DOWNLOADS_DIR / "wav"
TARGET_SR     = 44_100


def find_mp3s(root: Path) -> list[Path]:
    return sorted(root.rglob("*.mp3"))


def safe_stem(path: Path) -> str:
    """Strip YouTube-style suffixes and trim to a clean filename."""
    return path.stem.strip()


def convert(src: Path, out_dir: Path, overwrite: bool) -> bool:
    dest = out_dir / f"{safe_stem(src)}.wav"

    if dest.exists() and not overwrite:
        print(f"  skip  {src.name}")
        return False

    try:
        y, sr = librosa.load(str(src), sr=TARGET_SR, mono=False)

        # Ensure stereo (2, N)
        if y.ndim == 1:
            y = np.stack([y, y])

        # Normalise peak to avoid clipping
        peak = float(np.max(np.abs(y)))
        if peak > 1e-8:
            y = y / peak

        sf.write(str(dest), y.T, TARGET_SR, subtype="PCM_16")
        dur = y.shape[1] / TARGET_SR
        m, s = divmod(int(dur), 60)
        print(f"  done  {src.name[:70]}  →  {m}:{s:02d}")
        return True

    except Exception as e:
        print(f"  FAIL  {src.name}  —  {e}", file=sys.stderr)
        return False


def main():
    p = argparse.ArgumentParser(description="MP3 → WAV batch converter")
    p.add_argument("--out",       default=str(DEFAULT_OUT),
                   help=f"Output directory (default: {DEFAULT_OUT})")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-convert files that already have a WAV output")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mp3s = find_mp3s(DOWNLOADS_DIR)
    # Exclude any MP3s that are inside the output dir itself
    mp3s = [f for f in mp3s if out_dir not in f.parents]

    if not mp3s:
        print("No MP3 files found.")
        return

    print(f"Found {len(mp3s)} MP3 files  →  output: {out_dir}\n")

    done = skipped = failed = 0
    for i, src in enumerate(mp3s, 1):
        print(f"[{i:>3}/{len(mp3s)}]", end="  ")
        result = convert(src, out_dir, args.overwrite)
        if result is True:
            done += 1
        elif result is False:
            skipped += 1
        else:
            failed += 1

    print(f"\nDone: {done}  |  Skipped (already exist): {skipped}  |  Failed: {failed}")
    print(f"WAVs saved to: {out_dir}")


if __name__ == "__main__":
    main()
