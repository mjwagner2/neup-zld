#!/bin/bash
mkdir -p results logs
python3 core/htc_worker.py "$@"
