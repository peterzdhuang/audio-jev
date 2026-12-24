#!/bin/sh
# Makes a small build folder with only what the image needs (sources, page, student model, CMU dictionary).
# The models live outside this git repo, so the image cannot be built from the repo alone.
#   deploy/stage.sh OUT_DIR [MODELS_DIR]     then: docker build OUT_DIR   or   cd OUT_DIR && railway up
set -eu
out=${1:?usage: stage.sh OUT_DIR [MODELS_DIR]}
repo=$(cd "$(dirname "$0")/.." && pwd)
data=$repo/../audio-decider-data
models=${2:-$data/distill/models}
rm -rf "$out"
mkdir -p "$out/audio-decider/server" "$out/audio-decider/cpp/src" "$out/audio-decider/web" \
  "$out/audio-decider-data/step3c/models" "$out/audio-decider-data/raw/cmudict"
cp "$repo/deploy/Dockerfile" "$repo/deploy/.dockerignore" "$out/"
cp "$repo"/server/Makefile "$repo"/server/*.cpp "$repo"/server/*.h "$out/audio-decider/server/"
cp "$repo"/cpp/src/model.* "$repo"/cpp/src/spectrogram.* "$out/audio-decider/cpp/src/"
cp "$repo"/web/index.html "$repo"/web/worklet.js "$out/audio-decider/web/"
# The image keeps the old folder name step3c/models, the server's built-in path, whatever model is inside.
# The server reads only these model files (cpp/src/model.cpp); weights.pt is for Python.
cp "$models"/sound_encoder.onnx "$models"/word_encoder.onnx "$models"/none_score.onnx "$models"/scale.txt \
  "$out/audio-decider-data/step3c/models/"
# The word bank: only models whose `none` sees the options have one. Without it such a server refuses to start.
for f in bank.f32 bank_sounds.txt; do
  if [ -f "$models/$f" ]; then cp "$models/$f" "$out/audio-decider-data/step3c/models/"; fi
done
cp "$data"/raw/cmudict/cmudict.dict "$data"/raw/cmudict/LICENSE "$out/audio-decider-data/raw/cmudict/"
du -sh "$out"
