param(
    [string]$BuildDir = (Join-Path $PSScriptRoot "..\build"),
    [string[]]$Targets = @("test_cpp_station.exe", "test_golden_replay.exe")
)

$ErrorActionPreference = "Stop"

$gflags = Get-Command "gflags.exe" -ErrorAction SilentlyContinue
if (-not $gflags) {
    $candidates = @(
        "${env:ProgramFiles(x86)}\Windows Kits\10\Debuggers\x64\gflags.exe",
        "${env:ProgramFiles}\Windows Kits\10\Debuggers\x64\gflags.exe"
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) {
            $gflags = Get-Item $cand
            break
        }
    }
}

if (-not $gflags) {
    Write-Host "[SKIP] gflags.exe not found. Install 'Windows SDK Debugging Tools' (Debugging Tools for Windows x64) to enable PageHeap verification."
    exit 0
}

$gflagsExe = if ($gflags -is [System.Management.Automation.CommandInfo]) { $gflags.Source } else { $gflags.FullName }
$enabled = [System.Collections.Generic.List[string]]::new()

try {
    foreach ($exe in $Targets) {
        Write-Host "[PAGEHEAP] Enabling full PageHeap for $exe ..."
        & $gflagsExe /p /enable $exe /full
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to enable PageHeap for $exe (may require elevated administrator prompt)."
        }
        $enabled.Add($exe)
    }

    Write-Host "[PAGEHEAP] Running CTest under full PageHeap ..."
    & ctest --test-dir $BuildDir --output-on-failure
    if ($LASTEXITCODE -ne 0) {
        throw "CTest failed under PageHeap!"
    }
    Write-Host "[PAGEHEAP] All CTest suites passed under PageHeap."
}
finally {
    foreach ($exe in $enabled) {
        Write-Host "[PAGEHEAP] Disabling PageHeap for $exe ..."
        & $gflagsExe /p /disable $exe | Out-Null
    }
}
