#!/bin/bash
set -eu
# Use a compatible Python with a preinstalled matching CANN + NPU runtime.
cd "$(dirname "$0")"
dest="${1:-.venv}"
if test -e "$dest"; then echo "Choose a new environment path" >&2; exit 1; fi
python -m venv --system-site-packages --without-pip "$dest"
python -m pip --python "$dest/bin/python" install -r requirements-ui.txt
"$dest/bin/python" build.py
"$dest/bin/python" dist/npushift.pyz doctor
cp dist/npushift.pyz "$dest/bin/npushift"
chmod +x "$dest/bin/npushift"
