#!/usr/bin/env bash
# Runs one command inside the locked sandbox container (offline, CPU-only) in /work, as the unprivileged user.
#   bash sandbox/sx.sh "python train.py --epochs 1"
# The container must be running: docker run -d --name gorilla-run ... gorilla-sandbox --hold (see README).
MSYS_NO_PATHCONV=1 docker exec -u 1000 -w /work gorilla-run bash -c "$*"
