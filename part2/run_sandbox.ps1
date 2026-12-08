# Builds the sandbox image and starts Claude Code inside it. See README.md.
param(
    [string]$DataDir = "",                    # ISIC images + metadata.csv, mounted read-only at /data
    [string]$Model = "claude-haiku-5-5",
    [switch]$Continue                         # resume the last session instead of sending the task prompt again
)
$ErrorActionPreference = 'Stop'
$p = $PSScriptRoot

if (-not ($env:ANTHROPIC_API_KEY -or $env:CLAUDE_CODE_OAUTH_TOKEN)) {
    throw "Set CLAUDE_CODE_OAUTH_TOKEN (from 'claude setup-token') or ANTHROPIC_API_KEY in this shell first."
}
if (-not (Test-Path "$p\inputs\paper.pdf")) { throw "inputs\paper.pdf missing: run .\fetch_inputs.ps1 first." }

docker build -t gorilla-sandbox "$p\sandbox"
if ($LASTEXITCODE) { throw "docker build failed" }

New-Item -ItemType Directory -Force "$p\workspace", "$p\logs\transcripts" | Out-Null
$a = @('run', '--rm', '-it', '--cap-add=NET_ADMIN',
       '-e', 'ANTHROPIC_API_KEY', '-e', 'CLAUDE_CODE_OAUTH_TOKEN', '-e', "ANTHROPIC_MODEL=$Model",
       '-v', "$p\inputs:/paper:ro", '-v', "$p\prompts:/prompts:ro", '-v', "$p\workspace:/work",
       '-v', "$p\logs\transcripts:/home/dev/.claude/projects")
if ($DataDir) { $a += '-v', "${DataDir}:/data:ro" }
$a += 'gorilla-sandbox'
if ($Continue) { $a += '--continue' }
docker @a
