#!/usr/bin/env bash
cd "$(dirname "$0")/.."
PY=E:/gapsense/venv/Scripts/python bash experiments/finish_pending.sh >> outputs/logs/finish_pending.log 2>&1
