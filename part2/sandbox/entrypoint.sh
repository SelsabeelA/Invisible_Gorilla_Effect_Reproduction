#!/usr/bin/env bash
# Locks the container to api.anthropic.com, proves it, then starts Claude Code as an unprivileged user.
set -euo pipefail

ips=$(getent ahostsv4 api.anthropic.com | awk '{print $1}' | sort -u)
[ -n "$ips" ] || { echo "Cannot resolve api.anthropic.com"; exit 1; }

iptables -A OUTPUT -o lo -j ACCEPT
# ponytail: DNS stays open because the API lookup needs it; it is not a route to the web or GitHub.
iptables -A OUTPUT -p udp --dport 53 -j ACCEPT
for ip in $ips; do iptables -A OUTPUT -p tcp -d "$ip" --dport 443 -j ACCEPT; done
iptables -A OUTPUT -j REJECT
ip6tables -A OUTPUT -o lo -j ACCEPT 2>/dev/null && ip6tables -A OUTPUT -j REJECT 2>/dev/null || true

for h in github.com raw.githubusercontent.com pypi.org arxiv.org; do
  if curl -s --max-time 5 -o /dev/null "https://$h"; then echo "ISOLATION FAILED: $h is reachable"; exit 1; fi
done
curl -s --max-time 10 -o /dev/null https://api.anthropic.com || { echo "api.anthropic.com is unreachable"; exit 1; }
echo "Isolation OK: only api.anthropic.com is reachable. Model: ${ANTHROPIC_MODEL:-default}"

# --hold: keep the locked container up for `docker exec` sessions (sandbox/sx.sh) instead of starting Claude Code.
[ "${1:-}" = "--hold" ] && exec sleep infinity

# No arguments = fresh session that starts with the task prompt; otherwise pass them on (e.g. --continue).
[ $# -gt 0 ] || set -- "$(cat /prompts/task.md)"

# Drop root and every capability, so the LLM cannot change the firewall.
exec setpriv --reuid=1000 --regid=1000 --clear-groups --inh-caps=-all --bounding-set=-all \
  env HOME=/home/dev /home/dev/.local/bin/claude --dangerously-skip-permissions "$@"
