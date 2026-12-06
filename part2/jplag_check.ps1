# Contamination check: JPlag similarity between the LLM's code (workspace\) and the authors' code.
# Run only AFTER the LLM session, so the authors' code is never on disk while it works.
# Needs Docker and jplag.jar (github.com/jplag/JPlag/releases, *-jar-with-dependencies.jar) in this folder;
# Java runs in the eclipse-temurin:25-jre image (JPlag 6.3 needs Java 25), so nothing is installed on the host.
param(
    # Official repo, linked from the arXiv abstract.
    [string]$AuthorsRepo = "https://github.com/HarryAnthony/Invisible_Gorilla_Effect"
)
$ErrorActionPreference = 'Stop'
$run = "$PSScriptRoot\jplag_run"   # never mounted into the sandbox
if (Test-Path $run) { Remove-Item -Recurse -Force $run }

git clone --depth 1 --quiet $AuthorsRepo "$run\clone"
if ($LASTEXITCODE) { throw "git clone failed" }

# One folder per submission. Third-party libraries vendored in the authors' repo are left out so they can't dilute the score.
robocopy "$run\clone" "$run\submissions\authors" *.py /S /XD zennit crp bayesian_torch __pycache__ .git | Out-Null
robocopy "$PSScriptRoot\workspace" "$run\submissions\llm" *.py /S /XD __pycache__ | Out-Null

docker run --rm -v "${PSScriptRoot}:/j" eclipse-temurin:25-jre `
    java -jar /j/jplag.jar -l python3 -M RUN --csv-export --overwrite -r /j/jplag_report /j/jplag_run/submissions

# Don't leave the authors' code next to the workspace for a later LLM session (the .jplag report embeds it too).
Remove-Item -Recurse -Force $run
