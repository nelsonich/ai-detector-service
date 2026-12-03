#!/bin/sh
# Download DroidCollection (train, dev and test, about 650 MB) into data/droid.
# Safe to re-run: finished files are skipped and interrupted downloads resume.
set -eu

DEST="$(cd "$(dirname "$0")/.." && pwd)/data/droid"
BASE="https://huggingface.co/datasets/project-droid/DroidCollection/resolve/main/data"
FILES="train-00000-of-00003 train-00001-of-00003 train-00002-of-00003 dev-00000-of-00001 test-00000-of-00001"

mkdir -p "$DEST"
for name in $FILES; do
    out="$DEST/$name.parquet"
    if [ -f "$out" ]; then
        echo "$name: already there"
        continue
    fi
    echo "$name: downloading"
    # A .part file keeps a half-finished download from passing for a complete one.
    curl -fL --no-progress-meter -C - --retry 5 --retry-delay 5 -o "$out.part" "$BASE/$name.parquet"
    mv "$out.part" "$out"
done
echo "DroidCollection is in $DEST"
