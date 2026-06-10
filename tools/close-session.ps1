param(
    [Parameter(Mandatory = $true)]
    [string]$Summary,

    [string]$LessonsLearned = "",
    [string]$WentRight = "",
    [string]$WentWrong = "",
    [string]$NextSteps = "",
    [string]$Root = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Root = (Resolve-Path (Join-Path $scriptDir "..")).Path
}

Set-Location $Root

$sessionDir = ".codex\sessions"
if (-not (Test-Path $sessionDir)) {
    New-Item -ItemType Directory -Force -Path $sessionDir | Out-Null
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$notePath = Join-Path $sessionDir "$timestamp-session.md"

$gitStatus = if (Test-Path ".git") {
    git status --short
} else {
    "No git repository exists."
}

$openTicketNames = Get-ChildItem -LiteralPath ".codex\tickets\open" -Filter "*.md" -ErrorAction SilentlyContinue |
    Sort-Object Name |
    ForEach-Object { "- $($_.Name)" }

if (-not $openTicketNames) {
    $openTicketNames = @("- No open tickets.")
}

$gitStatusBlock = ($gitStatus | ForEach-Object { "    $_" }) -join "`r`n"

$content = @"
# Session $timestamp

## Summary

$Summary

## Lessons Learned

$LessonsLearned

## What Went Right

$WentRight

## What Went Wrong

$WentWrong

## Open Tickets After Session

$($openTicketNames -join "`r`n")

## Proposed Next Steps

$NextSteps

## Git Status At Close

$gitStatusBlock
"@

Set-Content -LiteralPath $notePath -Value $content -Encoding UTF8

Write-Output "Wrote session note: $notePath"
Write-Output ""
Write-Output "Git status:"
if (Test-Path ".git") {
    git status --short --branch
} else {
    Write-Output "No git repository exists."
}
