#!/usr/bin/env bash
# Continuum's FlashInfer 0.3.0 has no prebuilt kernels and compiles them at boot ("Warming up FlashInfer attention.").
# With the host's only toolkit, /usr/local/cuda = 13.4, that build fails in torch 2.8.0's ATen/core/List_inl.h:201
# (LOG.md section 3.8). Handoff section 3.8's remedy, apt-get install cuda-toolkit-12-9, installs nothing here: the
# provider's /etc/apt/preferences.d/02-non-ubuntu-origins-lock pins every NVIDIA-origin package to -1. So this unpacks
# NVIDIA's own 12.9.1 redistributable archives (nvcc, cudart, cccl), checked against the release's sha256 manifest,
# into the login user's home, and prints the two lines a Continuum launch exports. Only Continuum's process gets them:
# the cu130 venvs (vLLM 0.33, TokenCake) build with 13.4 and must not see a 12.x CUDA_HOME.
#   host: bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/cuda129_redist.sh
# Touches: /home/wanhr/.local/cuda-12.9 (about 340 MB), a temporary folder for the archives. Needs no sudo.
set -euo pipefail
T=/home/wanhr/.local/cuda-12.9
URL=https://developer.download.nvidia.com/compute/cuda/redist
if [ ! -x "$T/bin/nvcc" ]; then
  D=$(mktemp -d)
  curl -fsSL -o "$D/redistrib_12.9.1.json" "$URL/redistrib_12.9.1.json"
  mkdir -p "$T"
  for c in cuda_nvcc cuda_cudart cuda_cccl; do
    read -r rel sum < <(python3 -I -c "import json, sys
e = json.load(open(sys.argv[1]))[sys.argv[2]]['linux-x86_64']
print(e['relative_path'], e['sha256'])" "$D/redistrib_12.9.1.json" "$c")
    curl -fsSL -o "$D/${rel##*/}" "$URL/$rel"
    [ "$(sha256sum "$D/${rel##*/}" | cut -c1-64)" = "$sum" ] || { echo "STOP: ${rel##*/} does not match the manifest"; exit 1; }
    tar -xJf "$D/${rel##*/}" -C "$T" --strip-components=1
    echo "unpacked ${rel##*/} (sha256 matches the 12.9.1 manifest)"
  done
  ln -sfn lib "$T/lib64"
  rm -rf "$D"
fi
"$T/bin/nvcc" --version | tail -2
echo "export CUDA_HOME=$T PATH=$T/bin:\$PATH"
