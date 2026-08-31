param(
    [string]$RepoRoot = (Resolve-Path "$PSScriptRoot\..\..\.."),
    [string]$OutputDir = "$PSScriptRoot\..\build\demo"
)

$env:PYTHONPATH = (Resolve-Path "$PSScriptRoot\..\src")
python -m gsprof demo --repo-root $RepoRoot --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

