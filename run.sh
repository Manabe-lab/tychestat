#!/bin/sh
# TycheStat を起動してブラウザで開く (Linux / macOS)
cd "$(dirname "$0")/backend" || exit 1
exec ../.venv/bin/python -m statbench "$@"
