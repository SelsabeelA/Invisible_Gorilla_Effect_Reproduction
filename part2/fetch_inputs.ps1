# Downloads what the sandboxed LLM may read: the paper and the ISIC annotation lists (plain-text data, no code).
param(
    # Official repo (linked from the arXiv abstract); only files under data/ISIC/annotations/ are taken.
    [string]$Repo = "HarryAnthony/Invisible_Gorilla_Effect",
    [string]$Ref = "main"
)
$ErrorActionPreference = 'Stop'
$in = "$PSScriptRoot\inputs"
New-Item -ItemType Directory -Force $in | Out-Null

Invoke-WebRequest -UseBasicParsing "https://arxiv.org/pdf/2602.20068" -OutFile "$in\paper.pdf"

$tree = Invoke-RestMethod "https://api.github.com/repos/$Repo/git/trees/${Ref}?recursive=1"
$files = $tree.tree | Where-Object { $_.type -eq 'blob' -and $_.path -like 'data/ISIC/annotations/*' }
foreach ($f in $files) {
    $dst = Join-Path $in ($f.path -replace '^data/ISIC/annotations/', 'annotations/ISIC/')
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/$Repo/$Ref/$($f.path -replace ' ', '%20')" -OutFile $dst
}
Write-Host "Saved paper.pdf and $($files.Count) annotation lists to $in"
Write-Host "Add the supplementary yourself as inputs\supplementary.pdf (CVPR open access), unless paper.pdf already includes it."
