param(
    [ValidateSet("baseline", "diff", "strict")]
    [string]$Mode = "diff",
    [string[]]$Files = @(),
    [int]$MaxParallel = 4
)

$ErrorActionPreference = "Stop"

$CppRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $CppRoot "..")).Path
$BuildDir = Join-Path $CppRoot "build"
$CompileDbPath = Join-Path $BuildDir "compile_commands.json"
$BaselinePath = Join-Path $CppRoot "static_analysis_baseline.json"
$ClangTidyExe = "D:\msys2\ucrt64\bin\clang-tidy.exe"
$CppcheckExe = "D:\msys2\ucrt64\bin\cppcheck.exe"

if (-not (Test-Path $ClangTidyExe)) { throw "clang-tidy.exe not found at $ClangTidyExe" }
if (-not (Test-Path $CppcheckExe)) { throw "cppcheck.exe not found at $CppcheckExe" }
if (-not (Test-Path $CompileDbPath)) {
    throw "compile_commands.json not found at $CompileDbPath. Run CMake configure first."
}

$StrictPatterns = @(
    '^src/database\.cpp$',
    '^src/db/(sqlite_wal_manager|schema_migrator|config_optics_repo|inspection_repo|runtime_capture_repo|evidence_model_repo)\.cpp$',
    '^src/db/sqlite_helpers\.hpp$',
    '^src/http_server\.cpp$',
    '^src/http/.*',
    '^src/training_manager\.cpp$',
    '^src/training/(training_internal\.hpp|(coco_dataset_io|dataset_sample_store|dataset_bootstrap|training_orchestrator|mlp_trainer)\.cpp)$',
    '^src/vision_engine\.cpp$',
    '^src/vision/(vision_internal\.hpp|(view_and_contact|simulation_engine|optics_calib|camera_dshow|model_and_frame_access|target_tracker|hud_renderer|label_roi_and_calib|vision_evidence_dispatch|vision_pipeline)\.cpp)$',
    '^src/evidence/.*',
    '^tests/test_golden_replay\.cpp$',
    '^tests/golden_frame_synth\.hpp$'
)

function Test-IsStrictFile([string]$RelPath) {
    foreach ($pat in $StrictPatterns) {
        if ($RelPath -match $pat) { return $true }
    }
    return $false
}

function ConvertTo-CppRelPath([string]$RawPath) {
    if ([string]::IsNullOrWhiteSpace($RawPath)) { return "" }
    $norm = $RawPath.Replace('\', '/')
    $norm = $norm -replace '/build/\.\./', '/'
    if ($norm -match 'cpp_backend/(.+)$') {
        $rel = $Matches[1]
    } else {
        $rel = $norm.TrimStart('./')
    }
    while ($rel -match '^\.\./') {
        $rel = $rel -replace '^\.\./', ''
    }
    return $rel
}

function Split-ShellArgs([string]$CmdLine) {
    $tokens = [System.Collections.Generic.List[string]]::new()
    $sb = [System.Text.StringBuilder]::new()
    $inQuotes = $false
    for ($i = 0; $i -lt $CmdLine.Length; $i++) {
        $ch = $CmdLine[$i]
        if ($ch -eq '"') {
            $inQuotes = -not $inQuotes
            continue
        }
        if ($ch -eq '\' -and $inQuotes -and ($i + 1) -lt $CmdLine.Length -and $CmdLine[$i + 1] -eq '"') {
            [void]$sb.Append('"')
            $i++
            continue
        }
        if (-not $inQuotes -and [char]::IsWhiteSpace($ch)) {
            if ($sb.Length -gt 0) {
                $tokens.Add($sb.ToString())
                $sb.Clear() | Out-Null
            }
            continue
        }
        [void]$sb.Append($ch)
    }
    if ($sb.Length -gt 0) {
        $tokens.Add($sb.ToString())
    }
    return $tokens
}

function Resolve-RelInclude([string]$IncPath) {
    $norm = $IncPath.Replace('\', '/')
    if ($norm -match 'cpp_backend/(.+)$') {
        return "../" + $Matches[1]
    }
    return $norm
}

# Build sanitized compile_commands.json + per-TU flag table
$SanitizedDir = Join-Path $BuildDir "clang_tidy_db"
$LogsDir = Join-Path $SanitizedDir "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

$RawDb = Get-Content $CompileDbPath -Raw -Encoding UTF8 | ConvertFrom-Json
$SanitizedEntries = [System.Collections.Generic.List[object]]::new()
$TuMap = @{}

foreach ($entry in $RawDb) {
    $relPath = ConvertTo-CppRelPath $entry.file
    if (-not $relPath -or -not (Test-Path (Join-Path $CppRoot $relPath))) { continue }

    $rawTokens = Split-ShellArgs $entry.command
    $flags = [System.Collections.Generic.List[string]]::new()
    $flags.Add("--target=x86_64-w64-windows-gnu")

    for ($idx = 1; $idx -lt $rawTokens.Count; $idx++) {
        $tok = $rawTokens[$idx]
        if ($tok -eq "-Wa,-mbig-obj") { continue }
        if ($tok -eq "-o" -or $tok -eq "-c") {
            $idx++
            continue
        }
        if ($tok.StartsWith("@")) {
            $rspRel = $tok.Substring(1)
            $rspFull = Join-Path $BuildDir $rspRel
            if (Test-Path $rspFull) {
                $rspTokens = Split-ShellArgs (Get-Content $rspFull -Raw -Encoding UTF8)
                for ($r = 0; $r -lt $rspTokens.Count; $r++) {
                    $rt = $rspTokens[$r]
                    if ($rt -eq "-isystem" -and ($r + 1) -lt $rspTokens.Count) {
                        $flags.Add("-isystem")
                        $flags.Add((Resolve-RelInclude $rspTokens[$r + 1]))
                        $r++
                    } elseif ($rt.StartsWith("-I")) {
                        $flags.Add("-I" + (Resolve-RelInclude $rt.Substring(2)))
                    } else {
                        $flags.Add($rt)
                    }
                }
            }
            continue
        }
        if ($tok.StartsWith("-I")) {
            $flags.Add("-I" + (Resolve-RelInclude $tok.Substring(2)))
            continue
        }
        if ($tok -eq "-isystem" -and ($idx + 1) -lt $rawTokens.Count) {
            $flags.Add("-isystem")
            $flags.Add((Resolve-RelInclude $rawTokens[$idx + 1]))
            $idx++
            continue
        }
        $flags.Add($tok)
    }

    $quotedArgs = ($flags | ForEach-Object {
        if ($_ -match '\s') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join " "
    $relFromBuild = "../" + $relPath
    $SanitizedEntries.Add([PSCustomObject]@{
        directory = "."
        command   = "D:/msys2/ucrt64/bin/clang++.exe $quotedArgs -c `"$relFromBuild`""
        file      = $relFromBuild
    })

    if (-not $TuMap.ContainsKey($relPath)) {
        $TuMap[$relPath] = @{
            RelFromBuild = $relFromBuild
            Flags        = $flags.ToArray()
        }
    }
}

$SanitizedDbFile = Join-Path $SanitizedDir "compile_commands.json"
[System.IO.File]::WriteAllText(
    $SanitizedDbFile,
    ($SanitizedEntries | ConvertTo-Json -Depth 5),
    (New-Object System.Text.UTF8Encoding $false)
)

# Determine target TUs
$TargetTus = [System.Collections.Generic.List[string]]::new()
$ExplicitStrictFiles = [System.Collections.Generic.List[string]]::new()

if ($Files.Count -gt 0) {
    foreach ($rawArg in $Files) {
        foreach ($f in ($rawArg -split ',')) {
            $trimmed = $f.Trim()
            if ([string]::IsNullOrWhiteSpace($trimmed)) { continue }
            $rel = ConvertTo-CppRelPath $trimmed
            if ($TuMap.ContainsKey($rel)) {
                if (-not $TargetTus.Contains($rel)) { $TargetTus.Add($rel) }
            } else {
                # Header or pattern: add referencing strict TUs if header is in db/http/tests
                if (Test-IsStrictFile $rel) { $ExplicitStrictFiles.Add($rel) }
            }
        }
    }
    if ($TargetTus.Count -eq 0 -and $ExplicitStrictFiles.Count -gt 0) {
        foreach ($k in $TuMap.Keys) {
            if (Test-IsStrictFile $k) { $TargetTus.Add($k) }
        }
    }
} elseif ($Mode -eq "baseline") {
    foreach ($k in ($TuMap.Keys | Sort-Object)) { $TargetTus.Add($k) }
} elseif ($Mode -eq "strict") {
    foreach ($k in ($TuMap.Keys | Sort-Object)) {
        if (Test-IsStrictFile $k) { $TargetTus.Add($k) }
    }
} else {
    # diff mode: always check strict files + git modified files in cpp_backend
    foreach ($k in ($TuMap.Keys | Sort-Object)) {
        if (Test-IsStrictFile $k) { $TargetTus.Add($k) }
    }
    try {
        Push-Location $RepoRoot
        $gitStatus = git status --porcelain -- cpp_backend 2>$null
        Pop-Location
        foreach ($line in $gitStatus) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            $raw = $line.Substring(3).Trim()
            if ($raw -match '->\s*(.+)$') { $raw = $Matches[1].Trim() }
            $rel = ConvertTo-CppRelPath $raw
            if ($TuMap.ContainsKey($rel) -and -not $TargetTus.Contains($rel)) {
                $TargetTus.Add($rel)
            }
        }
    } catch {
        # Fallback already includes all strict files
    }
}

if ($TargetTus.Count -eq 0) {
    Write-Host "[STATIC] No matching C++ translation units to inspect."
    exit 0
}

Write-Host "[STATIC] Mode=$Mode | TUs=$($TargetTus.Count) | Running clang-tidy (workers=$MaxParallel)..."

# Run clang-tidy across TargetTus with bounded parallelism via Process + temp files
$Pending = [System.Collections.Generic.Queue[string]]::new()
foreach ($tu in $TargetTus) { $Pending.Enqueue($tu) }
$Active = [System.Collections.Generic.List[object]]::new()
$LogFiles = [System.Collections.Generic.List[object]]::new()

$IdxCounter = 0
while ($Pending.Count -gt 0 -or $Active.Count -gt 0) {
    while ($Pending.Count -gt 0 -and $Active.Count -lt $MaxParallel) {
        $tu = $Pending.Dequeue()
        $info = $TuMap[$tu]
        $IdxCounter++
        $outLog = Join-Path $LogsDir ("ct_${IdxCounter}_out.txt")
        $errLog = Join-Path $LogsDir ("ct_${IdxCounter}_err.txt")

        $argList = [System.Collections.Generic.List[string]]::new()
        $argList.Add($info.RelFromBuild)
        $argList.Add("--")
        foreach ($fl in $info.Flags) { $argList.Add($fl) }

        $argStr = ($argList | ForEach-Object {
            if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
        }) -join " "

        $proc = Start-Process -FilePath $ClangTidyExe `
            -ArgumentList $argStr `
            -WorkingDirectory $BuildDir `
            -NoNewWindow -PassThru `
            -RedirectStandardOutput $outLog `
            -RedirectStandardError $errLog

        $Active.Add([PSCustomObject]@{ Proc = $proc; Tu = $tu; OutLog = $outLog; ErrLog = $errLog })
    }

    Start-Sleep -Milliseconds 120
    $Still = [System.Collections.Generic.List[object]]::new()
    foreach ($item in $Active) {
        if ($item.Proc.HasExited) {
            $LogFiles.Add($item)
        } else {
            $Still.Add($item)
        }
    }
    $Active = $Still
}

$DiagRegex = [regex]'^(?<path>.+?):(?<line>\d+):(?<col>\d+):\s*(?<sev>warning|error):\s*(?<msg>.+?)\s*\[(?<check>[^\]]+)\]\s*$'
$SeenCt = @{}
$CtWarningsByFile = @{}
$ParseErrors = [System.Collections.Generic.List[string]]::new()
$StrictDiagnosticLines = [System.Collections.Generic.List[string]]::new()

foreach ($item in $LogFiles) {
    $lines = @()
    if (Test-Path $item.OutLog) { $lines += Get-Content $item.OutLog -Encoding UTF8 -ErrorAction SilentlyContinue }
    if (Test-Path $item.ErrLog) { $lines += Get-Content $item.ErrLog -Encoding UTF8 -ErrorAction SilentlyContinue }

    foreach ($ln in $lines) {
        $m = $DiagRegex.Match($ln)
        if (-not $m.Success) { continue }
        $diagPath = ConvertTo-CppRelPath $m.Groups["path"].Value
        if ($diagPath -match 'third_party' -or $diagPath -match '^[A-Za-z]:/') { continue }
        $check = $m.Groups["check"].Value
        if ($check -like 'clang-diagnostic-*' -and $m.Groups["sev"].Value -eq 'error') {
            $ParseErrors.Add("$($item.Tu): $ln")
            continue
        }
        $key = "$diagPath`:$($m.Groups['line'].Value)`:$($m.Groups['col'].Value)`:$check"
        if ($SeenCt.ContainsKey($key)) { continue }
        $SeenCt[$key] = $true

        if (-not $CtWarningsByFile.ContainsKey($diagPath)) { $CtWarningsByFile[$diagPath] = 0 }
        $CtWarningsByFile[$diagPath]++
        if (Test-IsStrictFile $diagPath) {
            $StrictDiagnosticLines.Add("[clang-tidy] $diagPath`:$($m.Groups['line'].Value): $($m.Groups['msg'].Value) [$check]")
        }
    }
}

if ($ParseErrors.Count -gt 0) {
    Write-Host "[FAIL] clang-tidy encountered $($ParseErrors.Count) parse/diagnostic errors:"
    $ParseErrors | Select-Object -First 20 | ForEach-Object { Write-Host "  $_" }
    exit 1
}

Write-Host "[STATIC] Running cppcheck across $($TargetTus.Count) TUs..."
$CppcheckArgs = @(
    "--enable=warning,performance,portability",
    "--std=c++20",
    "--suppress=missingIncludeSystem",
    "--suppress=*:*third_party*",
    "-I", "include",
    "--xml",
    "--xml-version=2"
) + $TargetTus

$ccOut = Join-Path $LogsDir "cppcheck_out.txt"
$ccErr = Join-Path $LogsDir "cppcheck_err.xml"
$ccArgStr = ($CppcheckArgs | ForEach-Object {
    if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
}) -join " "

$ccProc = Start-Process -FilePath $CppcheckExe `
    -ArgumentList $ccArgStr `
    -WorkingDirectory $CppRoot `
    -NoNewWindow -PassThru -Wait `
    -RedirectStandardOutput $ccOut `
    -RedirectStandardError $ccErr

if ($ccProc.ExitCode -ne 0) {
    Write-Host "[WARN] cppcheck exited with code $($ccProc.ExitCode)"
}

$SeenCc = @{}
$CcWarningsByFile = @{}
if (Test-Path $ccErr) {
    $xmlText = Get-Content $ccErr -Raw -Encoding UTF8
    if (-not [string]::IsNullOrWhiteSpace($xmlText)) {
        [xml]$doc = $xmlText
        $errs = $doc.results.errors.error
        foreach ($e in $errs) {
            $sev = [string]$e.severity
            if ($sev -notin @("error", "warning", "performance", "portability")) { continue }
            $id = [string]$e.id
            if ($id -eq "toomanyconfigs" -or $id -eq "missingIncludeSystem") { continue }
            $locs = @($e.location)
            if ($locs.Count -eq 0) { continue }
            $locFile = ConvertTo-CppRelPath ([string]$locs[0].file)
            if (-not $locFile -or $locFile -match 'third_party' -or $locFile -match '^[A-Za-z]:/') { continue }
            $locLine = [string]$locs[0].line
            $key = "$locFile`:$locLine`:$id"
            if ($SeenCc.ContainsKey($key)) { continue }
            $SeenCc[$key] = $true

            if (-not $CcWarningsByFile.ContainsKey($locFile)) { $CcWarningsByFile[$locFile] = 0 }
            $CcWarningsByFile[$locFile]++
            if (Test-IsStrictFile $locFile) {
                $StrictDiagnosticLines.Add("[cppcheck] $locFile`:$locLine`: $($e.msg) [$id]")
            }
        }
    }
}

# Aggregate totals per file
$AllSeenFiles = [System.Collections.Generic.HashSet[string]]::new()
foreach ($tu in $TargetTus) { [void]$AllSeenFiles.Add($tu) }
foreach ($k in $CtWarningsByFile.Keys) { [void]$AllSeenFiles.Add($k) }
foreach ($k in $CcWarningsByFile.Keys) { [void]$AllSeenFiles.Add($k) }

$SummaryByFile = [ordered]@{}
foreach ($f in ($AllSeenFiles | Sort-Object)) {
    $ct = if ($CtWarningsByFile.ContainsKey($f)) { [int]$CtWarningsByFile[$f] } else { 0 }
    $cc = if ($CcWarningsByFile.ContainsKey($f)) { [int]$CcWarningsByFile[$f] } else { 0 }
    $SummaryByFile[$f] = [ordered]@{
        clang_tidy = $ct
        cppcheck   = $cc
        total      = ($ct + $cc)
    }
}

if ($Mode -eq "baseline") {
    $baselineObj = [ordered]@{
        generated_at_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        clang_tidy_version = (& $ClangTidyExe --version | Select-Object -First 2) -join " "
        cppcheck_version = (& $CppcheckExe --version)
        files = $SummaryByFile
    }
    [System.IO.File]::WriteAllText(
        $BaselinePath,
        ($baselineObj | ConvertTo-Json -Depth 6),
        (New-Object System.Text.UTF8Encoding $false)
    )
    Write-Host "[STATIC] Baseline saved to $BaselinePath ($($SummaryByFile.Count) files)."
    foreach ($k in $SummaryByFile.Keys) {
        $item = $SummaryByFile[$k]
        if ($item.total -gt 0) {
            Write-Host ("  {0,-48} clang-tidy={1,3}  cppcheck={2,3}  total={3,3}" -f $k, $item.clang_tidy, $item.cppcheck, $item.total)
        }
    }
    exit 0
}

$Failures = [System.Collections.Generic.List[string]]::new()

# Strict files must have 0 warnings
foreach ($f in $SummaryByFile.Keys) {
    if (Test-IsStrictFile $f) {
        $tot = $SummaryByFile[$f].total
        if ($tot -gt 0) {
            $Failures.Add("Strict file '$f' has $tot warning(s) (expected 0).")
        }
    }
}

if ($Mode -eq "diff" -and (Test-Path $BaselinePath)) {
    $base = Get-Content $BaselinePath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($f in $SummaryByFile.Keys) {
        if (Test-IsStrictFile $f) { continue }
        $cur = $SummaryByFile[$f]
        $baseProp = $base.files.PSObject.Properties[$f]
        if ($null -eq $baseProp) {
            if ($cur.total -gt 0) {
                $Failures.Add("New/untracked file '$f' has $($cur.total) warning(s) (expected 0).")
            }
        } else {
            $prevTotal = [int]$baseProp.Value.total
            if ($cur.total -gt $prevTotal) {
                $Failures.Add("Legacy file '$f' regressed: $($cur.total) > baseline $prevTotal (ct=$($cur.clang_tidy), cc=$($cur.cppcheck)).")
            }
        }
    }
}

if ($StrictDiagnosticLines.Count -gt 0) {
    Write-Host "[STATIC] Strict file diagnostics:"
    $StrictDiagnosticLines | ForEach-Object { Write-Host "  $_" }
}

if ($Failures.Count -gt 0) {
    Write-Host "[FAIL] Static analysis gate failed:"
    $Failures | ForEach-Object { Write-Host "  - $_" }
    exit 1
}

Write-Host "[PASS] Static analysis gate ($Mode) passed with 0 strict warnings and 0 baseline regressions."
exit 0
