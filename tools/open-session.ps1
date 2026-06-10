param(
    [string]$Root = ""
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Root)) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Root = (Resolve-Path (Join-Path $scriptDir "..")).Path
}

function Write-Section {
    param([string]$Title)
    Write-Output ""
    Write-Output "## $Title"
}

Set-Location $Root

Write-Output "# Open Session Brief"
Write-Output "Repository: $Root"
Write-Output "Opened: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')"

Write-Section "Git Status"
if (Test-Path ".git") {
    git status --short --branch
} else {
    Write-Output "No git repository exists yet."
}

Write-Section "Compact Project Context"
if (Test-Path "PROJECT_CONTEXT.md") {
    Get-Content -Raw -LiteralPath "PROJECT_CONTEXT.md"
} else {
    Write-Output "PROJECT_CONTEXT.md is missing. Read THEPROJECT.txt and recreate the compact context."
}

Write-Section "Open Tickets"
$openTickets = Get-ChildItem -LiteralPath ".codex\tickets\open" -Filter "*.md" -ErrorAction SilentlyContinue | Sort-Object Name
if ($openTickets) {
    foreach ($ticket in $openTickets) {
        Write-Output ""
        Write-Output "### $($ticket.Name)"
        Get-Content -Raw -LiteralPath $ticket.FullName
    }
} else {
    Write-Output "No open tickets."
}

Write-Section "Latest Session Note"
$latestSession = Get-ChildItem -LiteralPath ".codex\sessions" -Filter "*.md" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if ($latestSession) {
    Write-Output "File: $($latestSession.Name)"
    Get-Content -Raw -LiteralPath $latestSession.FullName
} else {
    Write-Output "No prior session notes."
}

Write-Section "Suggested Next Steps"
if ($openTickets) {
    Write-Output "1. Pick the highest-priority open ticket that matches the project priority order."
    Write-Output "2. Confirm the task does not violate data leakage rules in AGENTS.md."
    Write-Output "3. Make the smallest useful change, update tickets, test it, and close the session."
} else {
    Write-Output "1. Create the next ticket from the project priority order in AGENTS.md."
    Write-Output "2. Start with required data acquisition and baseline pipeline tasks before optional extensions."
}
