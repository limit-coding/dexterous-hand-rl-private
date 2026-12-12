#!/bin/bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp './status.XXXXXXXX')
trap 'rm -f "$tmp"' EXIT
/usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=8 -o LogLevel=ERROR 3090 'cat ~/simtoolreal-gmh15-3090/stage3_axes/background/status.md' > "$tmp"
test -s "$tmp"
mv "$tmp" ../后台训练进展.md
