#!/usr/bin/env bash
# The host's Python 3.12 has no development headers, and every vLLM-family boot needs them: torch.compile makes Triton
# build its launcher ("driver.c ... fatal error: Python.h: No such file or directory", LOG.md section 3.8). Installing
# python3.12-dev would also upgrade the system Python (3.12.3-1ubuntu0.17 to 0.18) and libexpat1 on a shared box, so
# this extracts the headers package into the login user's home instead, checked against apt's signed index, and prints
# the CPATH a launch exports. CPython keeps its C ABI within 3.12, and both builds are upstream 3.12.3.
#   host: bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/python_headers.sh
# Touches: /home/wanhr/.local/python312-dev (about 30 MB), a temporary folder for the .deb. Needs no sudo.
set -euo pipefail
VER=3.12.3-1ubuntu0.18
T=/home/wanhr/.local/python312-dev
if [ ! -f "$T/usr/include/python3.12/Python.h" ]; then
  D=$(mktemp -d) && cd "$D" && apt-get download "libpython3.12-dev=$VER"
  want=$(apt-cache show "libpython3.12-dev=$VER" | awk '/^SHA256:/ {print $2; exit}')
  [ "$(sha256sum "libpython3.12-dev_${VER}_amd64.deb" | cut -c1-64)" = "$want" ] || { echo "STOP: the package does not match apt's index"; exit 1; }
  mkdir -p "$T" && dpkg-deb -x "libpython3.12-dev_${VER}_amd64.deb" "$T" && cd / && rm -rf "$D"
fi
# Ubuntu's python3.12/pyconfig.h includes <x86_64-linux-gnu/python3.12/pyconfig.h>, so the include root goes in too
H=$T/usr/include
echo "export CPATH=$H/python3.12:$H"
