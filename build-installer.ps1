<#
.SYNOPSIS
  Costruisce l'installer di BlackBone AI nella cartella dist (stesso procedimento
  usato per la 5.22): aggiorna il payload coi file attuali del progetto, scrive
  la versione scelta dentro installer\installer.py e produce
  dist\BlackBoneAI-Installer-<versione>.exe con PyInstaller.

.USO
  Doppio clic su build-installer.cmd (chiede la versione; Invio = attuale), oppure:

  powershell -ExecutionPolicy Bypass -File .\build-installer.ps1 -Version 5.23

  Opzioni:
    -Version 5.23        versione dell'installer (nome exe + APP_VERSION)
    -AppVersion 5.21     versione mostrata nell'app (VERSION in backend\config.py).
                         Se non data, usa -Version (installer e app allineati).
    -Yes                 nessuna domanda: usa versione attuale / valori dati
    -SkipDryRun          non lancia il dry-run di verifica dell'exe

  A fine build fa un dry-run dell'exe (--console --dry-run --gpu auto) e dice
  se ha rilevato correttamente scheda video e variante PyTorch.
#>
param(
    [string]$Version = "",
    [string]$AppVersion = "",
    [switch]$Yes,
    [switch]$SkipDryRun
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Inst = Join-Path $Root 'installer'
$Dist = Join-Path $Root 'dist'
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

function Read-Text($Path) { [System.IO.File]::ReadAllText($Path, [System.Text.Encoding]::UTF8) }
function Write-Text($Path, $Text) { [System.IO.File]::WriteAllText($Path, $Text, $Utf8NoBom) }
function Replace-First($Text, $Pattern, $Replacement) {
    $m = [regex]::Match($Text, $Pattern)
    if (-not $m.Success) { throw "Testo da sostituire non trovato: $Pattern" }
    return $Text.Substring(0, $m.Index) + $Replacement + $Text.Substring($m.Index + $m.Length)
}
function Robocopy-Tree($From, $To, [string[]]$Extra) {
    & robocopy $From $To /E @Extra /XF *.pyc *.log *.bak *.tmp /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy fallita ($From -> $To, codice $LASTEXITCODE)" }
}

Write-Host ""
Write-Host "=== BlackBone AI - builder installer ===" -ForegroundColor Cyan
Write-Host "Cartella progetto: $Root"

# --- Python da usare per PyInstaller (venv del progetto, ripiego: python nel PATH) ---
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $Py = $cmd.Source }
}
if (-not $Py -or -not (Test-Path $Py)) {
    throw "Non trovo Python (ne' venv\Scripts\python.exe ne' python nel PATH): crea prima l'ambiente, poi rilancia."
}
Write-Host "Python per la build: $Py"

# --- versione: leggi l'attuale da installer.py, chiedi o usa quella data ---
$installerPy = Join-Path $Inst 'installer.py'
$src = Read-Text $installerPy
$m = [regex]::Match($src, 'APP_VERSION = "([^"]+)"')
if (-not $m.Success) { throw "APP_VERSION non trovata in installer\installer.py" }
$current = $m.Groups[1].Value
if (-not $Version) {
    if ($Yes) { $Version = $current }
    else {
        $answer = Read-Host "Versione del nuovo installer (Invio = $current)"
        if ($answer) { $Version = $answer.Trim() } else { $Version = $current }
    }
}
if ($Version -notmatch '^\d+\.\d+(\.\d+)?$') { throw "Versione non valida: '$Version' (usa un formato tipo 5.23)" }
Write-Host "Versione installer: $Version"

# --- scrive le versioni nei sorgenti ---
$src = Replace-First $src 'APP_VERSION = "[^"]*"' "APP_VERSION = `"$Version`""
Write-Text $installerPy $src
Write-Host "installer\installer.py: APP_VERSION = $Version"
if (-not $AppVersion) { $AppVersion = $Version }
if ($AppVersion -notmatch '^\d+\.\d+(\.\d+)?$') { throw "AppVersion non valida: '$AppVersion'" }
$cfgPath = Join-Path $Root 'backend\config.py'
$cfg = Read-Text $cfgPath
$cfg = Replace-First $cfg 'VERSION = "[^"]*"' "VERSION = `"$AppVersion`""
Write-Text $cfgPath $cfg
Write-Host "backend\config.py: VERSION = $AppVersion"

# --- requirements: la cartella installer riceve copie sempre aggiornate ---
foreach ($f in 'requirements.txt', 'requirements-core.txt') {
    $s = Join-Path $Root $f
    if (Test-Path $s) {
        Copy-Item $s (Join-Path $Inst $f) -Force
        Write-Host "Sincronizzato installer\$f"
    }
}

# --- payload fresco dai sorgenti (mai storage/models dell'utente) ---
$payload = Join-Path $Inst 'payload'
Write-Host "Aggiorno il payload da backend\, frontend\ e assets\..."
foreach ($d in 'backend', 'frontend', 'assets') {
    $t = Join-Path $payload $d
    if (Test-Path $t) { Remove-Item $t -Recurse -Force }
}
Robocopy-Tree (Join-Path $Root 'backend') (Join-Path $payload 'backend') @('/XD', 'storage', 'models', '__pycache__', 'tests', '.git')
Robocopy-Tree (Join-Path $Root 'frontend') (Join-Path $payload 'frontend') @('/XD', '__pycache__')
Robocopy-Tree (Join-Path $Root 'assets') (Join-Path $payload 'assets') @()
foreach ($must in 'backend\main.py', 'backend\musicdl.py', 'backend\studio_fx.py', 'frontend\index.html', 'frontend\overlay.html') {
    if (-not (Test-Path (Join-Path $payload $must))) { throw "Payload incompleto: manca $must" }
}
$files = Get-ChildItem $payload -Recurse -File
Write-Host ("Payload OK: " + $files.Count + " file, " + [math]::Round(($files | Measure-Object Length -Sum).Sum / 1MB, 1) + " MB")

# --- PyInstaller (lo installa nel venv se manca) ---
& $Py -m PyInstaller --version *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "PyInstaller non c'e': lo installo nel venv..."
    & $Py -m pip install pyinstaller
    if ($LASTEXITCODE -ne 0) { throw "Installazione PyInstaller non riuscita" }
}

# --- build ---
$exeName = "BlackBoneAI-Installer-$Version"
Write-Host "Compilo $exeName.exe (ci vuole circa un minuto)..."
& $Py -m PyInstaller --onefile --windowed --name $exeName `
    --icon (Join-Path $Root 'assets\blackbone.ico') `
    --distpath $Dist --workpath (Join-Path $Inst 'build') --specpath $Inst `
    --add-data "$payload;payload" `
    --add-data "$(Join-Path $Root 'requirements-core.txt');." `
    --add-data "$(Join-Path $Root 'requirements.txt');." `
    --add-data "$Inst\installer.py;." `
    --add-data "$Inst\install_env.ps1;." `
    --add-data "$Inst\uninstall.ps1;." `
    --add-data "$Inst\blackbone.ico;." `
    $installerPy
if ($LASTEXITCODE -ne 0) { throw "PyInstaller terminata con codice $LASTEXITCODE" }

$exe = Join-Path $Dist "$exeName.exe"
if (-not (Test-Path $exe)) { throw "Exe non creato: $exe" }
$mb = [math]::Round((Get-Item $exe).Length / 1MB, 1)
Write-Host ""
Write-Host "FATTO: $exe ($mb MB)" -ForegroundColor Green

# --- verifica: dry-run dell'exe (non installa niente) ---
if (-not $SkipDryRun) {
    $testDest = Join-Path $env:TEMP "bb-build-$Version"
    Write-Host "Verifico l'exe con un dry-run (cartella temporanea, non installa)..."
    $out = & $exe --console --dry-run --gpu auto --dest $testDest 2>&1 | Out-String
    $gpuLine = ($out -split "`n" | Select-String 'PyTorch previsto' | Select-Object -First 1)
    if ($gpuLine) { Write-Host ("  " + $gpuLine.ToString().Trim()) }
    if ($out -match 'Installazione completata') {
        Write-Host "Dry-run exe: OK" -ForegroundColor Green
    } else {
        Write-Host "[avviso] Il dry-run non ha detto 'Installazione completata': controlla l'output qui sopra." -ForegroundColor Yellow
    }
}
