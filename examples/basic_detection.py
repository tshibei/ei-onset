"""Minimal end-to-end: load a recording, detect onsets, write a CSV."""

from pathlib import Path

from ei_onset import detect_onsets, load_recording


def main():
    raw = load_recording(Path("examples/data/sample.edf"))
    result = detect_onsets(raw, threshold=20.0)
    result.to_dataframe().to_csv("onsets.csv", index=False)
    print(f"Wrote {len(result.detections)} detections.")


if __name__ == "__main__":
    main()
