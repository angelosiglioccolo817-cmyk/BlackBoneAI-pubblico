<#
    install_env.ps1 - ambiente Python di BlackBone AI

    Uso:
        powershell -NoProfile -ExecutionPolicy Bypass -File install_env.ps1 -Dest "<cartella>" -Src "<sorgente>"

    Fa tre cose:
      1. sceglie un Python adatto (preferisce 3.10, poi 3.11/3.12/3.9/3.13) e crea il venv in <Dest>\venv
      2. rileva la scheda video NVIDIA e installa la build di PyTorch adatta:
         serie 50 (Blackwell) -> cu128, serie 40/30 (Ada/Ampere) -> cu124, serie 20/16/10 (Turing) -> cu121,
         nessuna GPU -> CPU
      3. installa requirements.txt tenendo ferma la build CUDA di torch
      4. scarica i modelli di base (hubert, rmvpe, campplus) e il codice di allenamento RVC:
         il pacchetto dell'installer resta piccolo, i pesi (oltre 500 MB) arrivano dal PC dell'utente
#>
[CmdletBinding()]
param(
    [string]$Dest = '',
    [string]$Src = '',
    [string]$PythonExe = '',
    [switch]$Cpu,
    [switch]$SkipRequirements,
    [switch]$SkipModels,
    [switch]$WithOptionalModels,
    [switch]$OnlyModels,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PYTHONIOENCODING = 'utf-8'

if (-not $Dest) { $Dest = Join-Path $env:LOCALAPPDATA 'BlackBoneAI' }
if (-not $Src) { $Src = $PSScriptRoot }
$Src = (Resolve-Path -LiteralPath $Src).Path
$Dest = [System.IO.Path]::GetFullPath($Dest)
$VenvDir = Join-Path $Dest 'venv'
$VenvPy = Join-Path $VenvDir 'Scripts\python.exe'

function Say { param($m) Write-Host $m -ForegroundColor Cyan }
function Ok { param($m) Write-Host "  [OK]  $m" -ForegroundColor Green }
function Note { param($m) Write-Host "  [..]  $m" -ForegroundColor DarkGray }
function Caution { param($m) Write-Host "  [!]   $m" -ForegroundColor Yellow }
function Bad { param($m) Write-Host "  [ERR] $m" -ForegroundColor Red }

function Get-BuildSpec {
    param([string]$Tag)
    switch ($Tag) {
        'cu128' { return [pscustomobject]@{ Tag = 'cu128'; Torch = '2.7.0'; Audio = '2.7.0'; Vision = '0.22.0'; Cuda = '12.8'; MinDriver = 570 } }
        'cu124' { return [pscustomobject]@{ Tag = 'cu124'; Torch = '2.6.0'; Audio = '2.6.0'; Vision = '0.21.0'; Cuda = '12.4'; MinDriver = 550 } }
        'cu121' { return [pscustomobject]@{ Tag = 'cu121'; Torch = '2.5.1'; Audio = '2.5.1'; Vision = '0.20.1'; Cuda = '12.1'; MinDriver = 525 } }
        'cu118' { return [pscustomobject]@{ Tag = 'cu118'; Torch = '2.6.0'; Audio = '2.6.0'; Vision = '0.21.0'; Cuda = '11.8'; MinDriver = 450 } }
        default { return [pscustomobject]@{ Tag = 'cpu'; Torch = '2.6.0'; Audio = '2.6.0'; Vision = '0.21.0'; Cuda = ''; MinDriver = 0 } }
    }
}

function Get-GpuInfo {
    $g = [pscustomobject]@{ Name = ''; Driver = ''; ComputeCap = 0.0; Source = '' }
    $smi = Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            $rows = & $smi.Source --query-gpu=name,driver_version --format=csv,noheader 2>$null
            if ($rows) {
                $parts = ([string]@($rows)[0]) -split ','
                $g.Name = $parts[0].Trim()
                if ($parts.Count -gt 1) { $g.Driver = $parts[1].Trim() }
                $g.Source = 'nvidia-smi'
            }
        } catch { }
        try {
            $cc = & $smi.Source --query-gpu=compute_cap --format=csv,noheader 2>$null
            if ($cc) {
                $ccText = ([string]@($cc)[0]).Trim()
                $ccVal = 0.0
                if ([double]::TryParse($ccText, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$ccVal)) {
                    $g.ComputeCap = $ccVal
                }
            }
        } catch { }
    }
    if (-not $g.Name) {
        try {
            $wmi = Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop |
                Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1
            if ($wmi) {
                $g.Name = $wmi.Name
                $g.Driver = $wmi.DriverVersion
                $g.Source = 'WMI'
            }
        } catch { }
    }
    return $g
}

function Get-GpuSeries {
    param([string]$Name)
    if (-not $Name) { return '' }
    $m = [regex]::Match($Name, '(?i)\b(RTX|GTX|GT|QUADRO|TESLA)\s*-?\s*(\d{3,4})\b')
    if ($m.Success) { return $m.Groups[2].Value.Substring(0, 2) }
    return ''
}

function Get-TagFromSeries {
    param([string]$Series)
    switch ($Series) {
        '50' { return 'cu128' }
        '40' { return 'cu124' }
        '30' { return 'cu124' }
        '20' { return 'cu121' }
        '16' { return 'cu121' }
        '10' { return 'cu121' }
        default { return '' }
    }
}

function Get-TagFromComputeCap {
    param([double]$Cc)
    if ($Cc -ge 12.0) { return 'cu128' }
    if ($Cc -ge 10.0) { return 'cu128' }
    if ($Cc -ge 9.0) { return 'cu124' }
    if ($Cc -ge 8.0) { return 'cu124' }
    if ($Cc -ge 7.5) { return 'cu121' }
    if ($Cc -ge 7.0) { return 'cu118' }
    if ($Cc -ge 6.0) { return 'cu118' }
    return 'cpu'
}

function Get-DriverMajor {
    param([string]$Driver)
    if (-not $Driver) { return 0 }
    $m = [regex]::Match($Driver, '(\d+)\.(\d+)')
    if (-not $m.Success) { return 0 }
    return [int]$m.Groups[1].Value
}

function Get-TagChain {
    param([string]$First)
    switch ($First) {
        'cu128' { return @('cu128', 'cpu') }
        'cu124' { return @('cu124', 'cu121', 'cu118', 'cpu') }
        'cu121' { return @('cu121', 'cu118', 'cpu') }
        'cu118' { return @('cu118', 'cpu') }
        default { return @('cpu') }
    }
}

function Get-PythonInfo {
    param([string]$Exe, [string[]]$Prefix = @())
    if (-not $Exe) { return $null }
    $code = 'import sys,json;print(json.dumps([sys.executable, list(sys.version_info[:3])]))'
    $argv = @($Prefix) + @('-c', $code)
    try {
        $out = & $Exe $argv 2>$null
    } catch { return $null }
    if (-not $out) { return $null }
    $line = ([string]@($out) | Where-Object { $_.Trim().StartsWith('[') } | Select-Object -First 1)
    if (-not $line) { return $null }
    try { $data = $line | ConvertFrom-Json } catch { return $null }
    $v = @($data[1])
    if ([int]$v[0] -ne 3) { return $null }
    return [pscustomobject]@{
        Exe     = [string]$data[0]
        Major   = [int]$v[0]
        Minor   = [int]$v[1]
        Patch   = [int]$v[2]
        Version = "$([int]$v[0]).$([int]$v[1]).$([int]$v[2])"
    }
}

function Get-TorchState {
    param([string]$Py)
    if (-not (Test-Path -LiteralPath $Py)) { return $null }
    $code = @'
import json
try:
    import torch
    info = {
        "version": torch.__version__,
        "cuda": torch.version.cuda or "",
        "available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
except Exception as e:
    info = {"error": type(e).__name__, "version": "", "cuda": "", "available": False, "device": ""}
print(json.dumps(info))
'@
    $out = $code | & $Py - 2>$null
    if (-not $out) { return $null }
    $line = ([string]@($out) | Where-Object { $_.Trim().StartsWith('{') } | Select-Object -First 1)
    if (-not $line) { return $null }
    try { return ($line | ConvertFrom-Json) } catch { return $null }
}

function Invoke-Pip {
    param([string]$Py, [string[]]$PipArgs, [int]$Retries = 10)
    & $Py -m pip @PipArgs --retries $Retries --timeout 30 | Out-Host
    return $LASTEXITCODE
}

Say ''
Say '  --- Ambiente Python e PyTorch ---'
Note "sorgente : $Src"
Note "destinazione: $Dest"

# spazio libero: servono ~9 GB (venv con PyTorch + modelli + cache)
$freeGB = 0.0
try {
    $root = [IO.Path]::GetPathRoot($Dest)
    if ($root) { $freeGB = [math]::Round((New-Object IO.DriveInfo($root)).AvailableFreeSpace / 1GB, 1) }
} catch { }
if ($freeGB -gt 0) {
    if ($freeGB -lt 9) {
        Caution "spazio libero insufficiente: $freeGB GB. Servono almeno 9 GB (venv + PyTorch + modelli)."
        Bad "Libera spazio su disco e rilancia l'installer."
        exit 1
    }
    Note "spazio libero su disco: $freeGB GB"
}

function Find-Python310 {
    param([string]$ExtraExe = '')
    $search = New-Object System.Collections.ArrayList
    if ($ExtraExe) { [void]$search.Add(@{ Exe = $ExtraExe; Prefix = @() }) }
    foreach ($v in @('3.10', '3.10-64')) {
        [void]$search.Add(@{ Exe = 'py'; Prefix = @("-$v") })
    }
    foreach ($n in @('python3.10', 'python')) {
        $cmd = Get-Command $n -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source) {
            [void]$search.Add(@{ Exe = $cmd.Source; Prefix = @() })
        }
    }
    foreach ($base in @(
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "$env:ProgramFiles\Python310\python.exe",
        "C:\Python310\python.exe"
    )) {
        if ($base -and (Test-Path -LiteralPath $base)) {
            [void]$search.Add(@{ Exe = $base; Prefix = @() })
        }
    }
    foreach ($regPath in @(
        'HKCU:\Software\Python\PythonCore\3.10\InstallPath',
        'HKLM:\Software\Python\PythonCore\3.10\InstallPath',
        'HKLM:\Software\WOW6432Node\Python\PythonCore\3.10\InstallPath'
    )) {
        try {
            if (Test-Path -LiteralPath $regPath) {
                $kp = Get-ItemProperty -LiteralPath $regPath -ErrorAction Stop
                if ($kp.'ExecutablePath' -and (Test-Path -LiteralPath $kp.'ExecutablePath')) {
                    [void]$search.Add(@{ Exe = [string]$kp.'ExecutablePath'; Prefix = @() })
                } elseif ($kp.'(default)') {
                    $cand = Join-Path ([string]$kp.'(default)') 'python.exe'
                    if (Test-Path -LiteralPath $cand) {
                        [void]$search.Add(@{ Exe = $cand; Prefix = @() })
                    }
                }
            }
        } catch { }
    }
    foreach ($c in $search) {
        $info = Get-PythonInfo -Exe $c.Exe -Prefix $c.Prefix
        if ($info -and $info.Major -eq 3 -and $info.Minor -eq 10) {
            return $info
        }
    }
    return $null
}

function Install-Python {
    # Scarica e installa Python 3.10.11 (solo per l'utente) quando il PC non ha un Python adatto.
    $url = 'https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe'
    $exe = Join-Path $env:TEMP 'python-3.10.11-amd64.exe'
    Note 'nessun Python 3.10 trovato: scarico Python 3.10.11 (circa 25 MB)...'
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $exe -UseBasicParsing -TimeoutSec 300
    } catch {
        Bad "Download di Python fallito: $($_.Exception.Message)"
        return $null
    }
    if (-not (Test-Path -LiteralPath $exe)) {
        Bad 'Download di Python fallito.'
        return $null
    }
    $targetDir = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310'
    Note 'installo Python 3.10.11 (per l''utente corrente, senza richiedere amministratore)...'
    try {
        $p = Start-Process -FilePath $exe -ArgumentList @(
            '/quiet', 'InstallAllUsers=0', 'PrependPath=0',
            'Include_launcher=1', 'Include_pip=1', 'Include_tcltk=1',
            'Include_test=0', 'Include_doc=0', "TargetDir=$targetDir"
        ) -Wait -PassThru
        if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) {
            Caution "installazione di Python terminata con codice $($p.ExitCode)"
        }
    } catch {
        Bad "Installazione di Python fallita: $($_.Exception.Message)"
        return $null
    }
    Remove-Item -LiteralPath $exe -Force -ErrorAction SilentlyContinue
    $found = Find-Python310 -ExtraExe (Join-Path $targetDir 'python.exe')
    if ($found) { return $found.Exe }
    return (Join-Path $targetDir 'python.exe')
}

function Install-FFmpeg {
    # Scarica ffmpeg (solo ffmpeg.exe e ffprobe.exe) nella cartella tools dell'app.
    $binDir = Join-Path $Dest 'tools\ffmpeg\bin'
    if (Test-Path -LiteralPath (Join-Path $binDir 'ffmpeg.exe')) {
        Ok 'ffmpeg gia'' presente.'
        return $true
    }
    $urls = @(
        'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip',
        'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'
    )
    $zip = Join-Path $env:TEMP 'blackbone_ffmpeg.zip'
    $got = $false
    foreach ($u in $urls) {
        Note "scarico ffmpeg ($u)"
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri $u -OutFile $zip -UseBasicParsing -TimeoutSec 900
            if ((Get-Item -LiteralPath $zip).Length -gt 20000000) { $got = $true; break }
        } catch {
            Caution "download ffmpeg fallito: $($_.Exception.Message)"
        }
    }
    if (-not $got) {
        Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
        Caution 'ffmpeg non scaricato: export MP3 non disponibile (WAV e FLAC funzionano).'
        return $false
    }
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        New-Item -ItemType Directory -Path $binDir -Force | Out-Null
        $archive = [System.IO.Compression.ZipFile]::OpenRead($zip)
        foreach ($e in $archive.Entries) {
            $base = $e.Name.ToLower()
            if (($base -eq 'ffmpeg.exe' -or $base -eq 'ffprobe.exe') -and $e.FullName -like '*bin*') {
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $binDir $e.Name), $true)
            }
        }
        $archive.Dispose()
    } catch {
        Caution "estrazione di ffmpeg fallita: $($_.Exception.Message)"
    }
    Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath (Join-Path $binDir 'ffmpeg.exe')) {
        Ok 'ffmpeg installato in tools\ffmpeg\bin.'
        return $true
    }
    Caution 'ffmpeg non disponibile: export MP3 disattivato (WAV e FLAC funzionano).'
    return $false
}

function Test-Hash {
    # Controlla lo SHA1 di un file (se $Sha1 e' vuoto il controllo viene saltato).
    param([string]$Path, [string]$Sha1 = '')
    if (-not $Sha1) { return $true }
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        $h = (Get-FileHash -LiteralPath $Path -Algorithm SHA1).Hash
        if ($h -eq $Sha1.ToUpper()) { return $true }
        Caution ("hash SHA1 diverso da quello atteso: $Path")
        return $false
    } catch {
        return $true   # se non riesco a verificare, non blocco l'installazione
    }
}

function Get-RemoteFile {
    # Scarica un file da Internet con ripresa (Range) e fino a 4 tentativi.
    # Con -Sha1 il file viene verificato: se l'hash non torna il download fallisce.
    param(
        [string]$Url,
        [string]$Dest,
        [long]$MinBytes = 1,
        [string]$Label = '',
        [string]$Sha1 = ''
    )
    if (-not $Label) { $Label = (Split-Path -Leaf $Dest) }
    if (Test-Path -LiteralPath $Dest) {
        $len = (Get-Item -LiteralPath $Dest).Length
        if ($len -ge $MinBytes -and (Test-Hash -Path $Dest -Sha1 $Sha1)) {
            Ok ("{0}: gia' presente ({1} MB)." -f $Label, [math]::Round($len / 1MB, 1))
            return $true
        }
        Remove-Item -LiteralPath $Dest -Force -ErrorAction SilentlyContinue
    }
    $dir = Split-Path -Parent $Dest
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $part = "$Dest.part"
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        $have = 0
        if (Test-Path -LiteralPath $part) { $have = (Get-Item -LiteralPath $part).Length }
        try {
            $req = [Net.HttpWebRequest]::Create($Url)
            $req.UserAgent = 'BlackBoneAI-Installer'
            $req.Timeout = 60000
            $req.ReadWriteTimeout = 300000
            if ($have -gt 0) { $req.AddRange([long]$have) }
            $resp = $req.GetResponse()
            $resumed = ($resp.StatusCode -eq [Net.HttpStatusCode]::PartialContent)
            $total = 0
            $cr = $resp.Headers['Content-Range']
            if ($cr) { $total = [int64](($cr -split '/')[-1]) }
            if (-not $total) { $total = [int64]$resp.ContentLength + $have }
            $in = $resp.GetResponseStream()
            if ($have -gt 0 -and -not $resumed) {
                $have = 0
                Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
            }
            $fs = [IO.File]::Open($part, [IO.FileMode]::Append, [IO.FileAccess]::Write)
            try {
                $buf = New-Object byte[] 1048576
                $sw = [Diagnostics.Stopwatch]::StartNew()
                $last = 0.0
                while (($read = $in.Read($buf, 0, $buf.Length)) -gt 0) {
                    $fs.Write($buf, 0, $read)
                    $have += $read
                    if (($sw.Elapsed.TotalSeconds - $last) -ge 3) {
                        $last = $sw.Elapsed.TotalSeconds
                        $speed = [math]::Round(($have / 1MB) / [math]::Max($sw.Elapsed.TotalSeconds, 0.1), 2)
                        Write-Host ("  [..]  {0}: {1} MB / {2} MB ({3} MB/s)" -f $Label, [math]::Round($have / 1MB, 1), [math]::Round($total / 1MB, 1), $speed) -ForegroundColor DarkGray
                    }
                }
            } finally {
                $fs.Dispose(); $in.Dispose(); $resp.Close()
            }
            $len = (Get-Item -LiteralPath $part).Length
            if ($len -lt $MinBytes) { throw "file incompleto ($len byte)" }
            Move-Item -LiteralPath $part -Destination $Dest -Force
            if (-not (Test-Hash -Path $Dest -Sha1 $Sha1)) {
                Remove-Item -LiteralPath $Dest -Force -ErrorAction SilentlyContinue
                throw "hash SHA1 non corrispondente"
            }
            Ok ("{0}: scaricato ({1} MB)." -f $Label, [math]::Round($len / 1MB, 1))
            return $true
        } catch {
            Caution ("{0}: connessione interrotta ({1}) - tentativo {2}/4." -f $Label, $_.Exception.Message, $attempt)
            Start-Sleep -Seconds (3 * $attempt)
        }
    }
    Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
    Caution ("{0}: download non riuscito. Scaricalo a mano da {1} e mettilo in {2}" -f $Label, $Url, $Dest)
    return $false
}

function Expand-FlatZip {
    # Estrae uno zip con una sola cartella radice dentro Dest, senza la cartella radice.
    param([string]$Zip, [string]$Dest)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    if (-not (Test-Path -LiteralPath $Dest)) { New-Item -ItemType Directory -Path $Dest -Force | Out-Null }
    $root = (Resolve-Path -LiteralPath $Dest).Path
    $archive = [System.IO.Compression.ZipFile]::OpenRead($Zip)
    try {
        $names = @($archive.Entries | ForEach-Object { $_.FullName } | Where-Object { $_ })
        $strip = $false
        if ($names.Count -gt 0) {
            $roots = @($names | ForEach-Object { ($_ -split '/')[0] } | Sort-Object -Unique)
            $strip = ($roots.Count -eq 1 -and ($names | Where-Object { $_ -like '*/*' }).Count -gt 0)
        }
        foreach ($e in $archive.Entries) {
            if (-not $e.Name) { continue }
            $rel = $e.FullName
            if ($strip -and $rel -like '*/*') { $rel = $rel.Substring($rel.IndexOf('/') + 1) }
            $rel = $rel.Replace('/', '\')
            if (-not $rel) { continue }
            $target = Join-Path $root $rel
            $full = [System.IO.Path]::GetFullPath($target)
            if (-not $full.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { continue }
            $parent = Split-Path -Parent $full
            if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $full, $true)
        }
    } finally {
        $archive.Dispose()
    }
}

function Ask-YesNo {
    # Domanda s/n. Se non c'e' una console interattiva vale la risposta predefinita.
    param([string]$Question, [bool]$Default = $true)
    $hint = if ($Default) { '(S/n)' } else { '(s/N)' }
    try {
        $ans = Read-Host "  $Question $hint"
    } catch {
        return $Default
    }
    if ($null -eq $ans) { return $Default }
    $ans = $ans.Trim()
    if (-not $ans) { return $Default }
    return ($ans -notmatch '^[nN]')
}

function Patch-RvcCode {
    # Il codice di allenamento RVC usa tostring_rgb(), rimossa da matplotlib 3.10:
    # senza questa patch l'allenamento si ferma alla prima epoca.
    # Inoltre, se matplotlib non e' installato lo spettrogramma non si puo' disegnare:
    # meglio saltare l'immagine di anteprima che fermare l'allenamento.
    param([string]$RvcDir)
    $p = Join-Path $RvcDir 'infer\lib\train\utils.py'
    if (-not (Test-Path -LiteralPath $p)) { return $false }
    try {
        $s = [IO.File]::ReadAllText($p)
    } catch {
        return $false
    }
    $changed = $false
    $old = 'data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep="")'
    if ($s.Contains($old)) {
        $new = "buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)`r`n    data = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[:, :, :3]"
        try {
            [IO.File]::WriteAllText($p, $s.Replace($old, $new), (New-Object Text.UTF8Encoding($false)))
            $changed = $true
        } catch {
            Caution ("patch del codice RVC non riuscita: " + $_.Exception.Message)
        }
    }
    $old2 = "def plot_spectrogram_to_numpy(spectrogram):`r`n    global MATPLOTLIB_FLAG`r`n    if not MATPLOTLIB_FLAG:`r`n        import matplotlib"
    if (-not $s.Contains($old2)) {
        $old2 = "def plot_spectrogram_to_numpy(spectrogram):`n    global MATPLOTLIB_FLAG`n    if not MATPLOTLIB_FLAG:`n        import matplotlib"
    }
    if ($s.Contains($old2)) {
        $new2 = "def plot_spectrogram_to_numpy(spectrogram):`n    global MATPLOTLIB_FLAG`n    try:`n        import matplotlib`n    except Exception:`n        import numpy as _np`n        return _np.zeros((64, 256, 3), dtype='uint8')`n    if not MATPLOTLIB_FLAG:"
        try {
            [IO.File]::WriteAllText($p, $s.Replace($old2, $new2), (New-Object Text.UTF8Encoding($false)))
            $changed = $true
        } catch {
            Caution ("patch del codice RVC non riuscita: " + $_.Exception.Message)
        }
    }
    if ($changed) { Ok 'codice RVC adattato a matplotlib 3.10+ (e senza matplotlib lo spettrogramma salta)' }
    return $changed
}

function Install-Models {
    # Scarica i modelli di base: il pacchetto dell'installer e' piccolo, i pesi arrivano qui.
    param([switch]$Optional)
    $modelsDir = Join-Path $Dest 'backend\models'
    $seedDir = Join-Path $Dest 'backend\seed-vc'
    $hf = 'https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main'
    $ok = $true

    $base = @(
        @{ Label = 'Encoder vocale (hubert_base.pt)'; Url = "$hf/hubert_base.pt"; Dest = (Join-Path $modelsDir 'hubert_base.pt'); Min = 100000000 }
        @{ Label = 'Pitch RMVPE (rmvpe.pt)'; Url = "$hf/rmvpe.pt"; Dest = (Join-Path $modelsDir 'rmvpe.pt'); Min = 100000000 }
        @{ Label = 'Voce Seed-VC (campplus)'; Url = 'https://huggingface.co/funasr/campplus/resolve/main/campplus_cn_common.bin'; Dest = (Join-Path $seedDir 'campplus_cn_common.bin'); Min = 10000000 }
        # separatore MDX23C (ONNX, 64 MB): alternativa piu' rapida a Demucs
        @{ Label = 'Separatore MDX23C (Kim_Vocal_2.onnx)'; Url = 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/Kim_Vocal_2.onnx'; Dest = (Join-Path (Join-Path $modelsDir 'mdx') 'Kim_Vocal_2.onnx'); Min = 60000000; Sha1 = 'C44D82E00247164AF561573AF9310461AA4BB384' }
    )
    foreach ($b in $base) {
        $sha = ''
        if ($b.ContainsKey('Sha1')) { $sha = $b.Sha1 }
        if (-not (Get-RemoteFile -Url $b.Url -Dest $b.Dest -MinBytes $b.Min -Label $b.Label -Sha1 $sha)) { $ok = $false }
    }

    # codice di allenamento RVC (zip da GitHub) -> tools\rvc
    $rvcDir = Join-Path $Dest 'tools\rvc'
    if (Test-Path -LiteralPath (Join-Path $rvcDir 'infer\modules\train\train.py')) {
        Ok 'codice di allenamento RVC gia'' presente.'
    } else {
        $zip = Join-Path $env:TEMP 'blackbone_rvc_code.zip'
        if (Get-RemoteFile -Url 'https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/archive/refs/tags/2.2.231006.zip' -Dest $zip -MinBytes 1000000 -Label 'codice di allenamento RVC') {
            try {
                Expand-FlatZip -Zip $zip -Dest $rvcDir
                Ok 'codice di allenamento RVC installato in tools\rvc.'
            } catch {
                Caution ("estrazione del codice RVC fallita: " + $_.Exception.Message)
            }
        }
        Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
    }
    [void](Patch-RvcCode -RvcDir $rvcDir)

    if ($Optional) {
        # basi per l'allenamento (servono solo se alleni voci): devono stare dove le cerca
        # il codice RVC, cioe' tools\rvc\assets\pretrained_v2
        $preDir = Join-Path (Join-Path $Dest 'tools\rvc') 'assets\pretrained_v2'
        foreach ($f in @('f0D40k.pth', 'f0G40k.pth')) {
            if (-not (Get-RemoteFile -Url "$hf/pretrained_v2/$f" -Dest (Join-Path $preDir $f) -MinBytes 30000000 -Label "base di allenamento $f")) { $ok = $false }
        }
        # separatore voce/strumentale (Demucs): ~1,3 GB
        if (Test-Path -LiteralPath $VenvPy) {
            $env:TORCH_HOME = Join-Path $Dest 'cache\torch'
            Note 'scarico i pesi del separatore Demucs (circa 1,3 GB)...'
            & $VenvPy -c "from demucs.pretrained import get_model; get_model('htdemucs_ft'); print('demucs ok')"
            if ($LASTEXITCODE -eq 0) { Ok 'separatore Demucs pronto.' } else { Caution 'separatore Demucs non scaricato: la separazione voce/strumentale non funzionera fino a scaricarlo dall''app.' }
        } else {
            Caution 'venv non trovato: separatore Demucs non scaricato (si scarica anche dall''app).'
        }
    }
    return $ok
}

# --- solo modelli (per completare un'installazione o ripararla) ----------------
if ($OnlyModels) {
    Say ''
    Say '  --- Modelli di base ---'
    $wantOptional = $WithOptionalModels.IsPresent
    if (-not $WithOptionalModels) {
        $wantOptional = Ask-YesNo -Question 'Scaricare anche i modelli opzionali (separazione Demucs ~1,3 GB + basi per l''allenamento ~206 MB)?' -Default $true
    }
    $mok = Install-Models -Optional:$wantOptional
    if ($mok) { Ok 'modelli di base pronti.' } else { Caution 'alcuni modelli non sono stati scaricati.' }
    exit ($(if ($mok) { 0 } else { 1 }))
}

# --- 1. scelta o installazione automatica di Python 3.10 -------------------
$py = Find-Python310 -ExtraExe $PythonExe
if (-not $py) {
    if ($DryRun) {
        Note '[dry-run] Python 3.10 non trovato: scaricherei e installerei Python 3.10.11'
    } else {
        $newPy = Install-Python
        if ($newPy) {
            $py = Find-Python310 -ExtraExe $newPy
        }
    }
}
if (-not $py -and -not $DryRun) {
    Bad "Nessun Python 3.10 trovato (e non e' stato possibile installarlo)."
    Bad "Installa Python 3.10 da python.org (scegli 'Add python.exe to PATH') e rilancia."
    exit 1
}
if ($py) {
    Ok "Python 3.10 selezionato: $($py.Version) ($($py.Exe))"
}

# --- 2. creazione affidabile del venv ----------------------------------------
$venvReady = $false
if (Test-Path -LiteralPath $VenvPy) {
    $vinfo = Get-PythonInfo -Exe $VenvPy
    if ($vinfo -and $vinfo.Major -eq 3 -and $vinfo.Minor -eq 10) {
        $venvReady = $true
        Ok "venv gia' presente e valido: $($vinfo.Version) ($VenvDir)"
    } else {
        Caution 'venv assente o non compatibile con Python 3.10: lo ricreo...'
    }
}
if (-not $venvReady) {
    if ($DryRun) {
        $pyLabel = if ($py) { $py.Exe } else { "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe" }
        Note "[dry-run] creerei il venv con $pyLabel -m venv $VenvDir"
    } else {
        if (-not (Test-Path -LiteralPath $Dest)) {
            New-Item -ItemType Directory -Path $Dest -Force | Out-Null
        }
        if (Test-Path -LiteralPath $VenvDir) {
            Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        Note "creazione venv con Python $($py.Version)..."
        & $py.Exe -m venv $VenvDir | Out-Host
        $venvExit = $LASTEXITCODE
        # Fallback: se -m venv senza pip ha fallito, riprova con --without-pip + ensurepip
        if ($venvExit -ne 0 -or -not (Test-Path -LiteralPath $VenvPy)) {
            Caution 'creazione venv standard non riuscita: riprovo con --without-pip e ensurepip...'
            if (Test-Path -LiteralPath $VenvDir) {
                Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            & $py.Exe -m venv --without-pip $VenvDir | Out-Host
            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $VenvPy)) {
                & $VenvPy -m ensurepip --upgrade | Out-Host
            }
        }
        $vcheck = Get-PythonInfo -Exe $VenvPy
        if (-not $vcheck -or -not (Test-Path -LiteralPath $VenvPy)) {
            Bad "Impossibile creare un venv funzionante in $VenvDir usando $($py.Exe)."
            exit 1
        }
        Ok "venv creato e verificato: $($vcheck.Version) ($VenvDir)"
    }
}

# --- 3. GPU ------------------------------------------------------------------
$gpu = Get-GpuInfo
$series = Get-GpuSeries $gpu.Name
$tag = ''
$reason = ''

if ($Cpu) {
    $tag = 'cpu'
    $reason = 'richiesta esplicita (-Cpu)'
} elseif (-not $gpu.Name) {
    $tag = 'cpu'
    $reason = 'nessuna GPU NVIDIA rilevata'
} else {
    $tagSeries = Get-TagFromSeries $series
    $tagCc = ''
    if ($gpu.ComputeCap -gt 0) { $tagCc = Get-TagFromComputeCap $gpu.ComputeCap }
    if ($tagCc -and $tagSeries -and $tagCc -ne $tagSeries) {
        $tag = $tagCc
        $reason = "compute capability $($gpu.ComputeCap) (serie $series non adatta)"
    } elseif ($tagSeries -and $tagCc) {
        $tag = $tagSeries
        $reason = "serie $series, compute capability $($gpu.ComputeCap)"
    } elseif ($tagSeries) {
        $tag = $tagSeries
        $reason = "serie $series"
    } elseif ($tagCc) {
        $tag = $tagCc
        $reason = "compute capability $($gpu.ComputeCap)"
    } else {
        $tag = 'cpu'
        $reason = 'GPU non riconosciuta'
    }
}

if ($gpu.Name) {
    Ok "Scheda video: $($gpu.Name) (driver $($gpu.Driver), rilevata con $($gpu.Source))"
} else {
    Caution 'Nessuna scheda video NVIDIA trovata: installo la build CPU di PyTorch.'
}

$driverMajor = Get-DriverMajor $gpu.Driver
$chain = @()
foreach ($t in (Get-TagChain $tag)) {
    $spec = Get-BuildSpec $t
    if ($t -eq 'cpu' -or $driverMajor -ge $spec.MinDriver) { $chain += $t }
}
if ($chain.Count -eq 0) { $chain = @('cpu') }
if ($chain[0] -ne $tag) {
    Caution "Driver troppo vecchio per $($tag): passo a $($chain[0])."
}
$targetTag = $chain[0]
$build = Get-BuildSpec $targetTag
$index = "https://download.pytorch.org/whl/$($build.Tag)"

if ($build.Tag -eq 'cpu') {
    Note "PyTorch: build CPU (torch $($build.Torch)+cpu) - $reason"
} else {
    Note "PyTorch: torch $($build.Torch)+$($build.Tag) (CUDA $($build.Cuda)) - $reason"
}

# --- 4. installazione di torch ------------------------------------------------
$installed = $null
$state = Get-TorchState -Py $VenvPy
if ($state -and $state.version) {
    $curBase = ([string]$state.version -split '\+')[0]
    $curTag = ''
    if ([string]$state.version -match '\+(.+)$') { $curTag = $matches[1] }
    if ($curBase -eq $build.Torch -and $curTag -eq $build.Tag) {
        $installed = $targetTag
        Ok "torch $($state.version) gia' installato e corretto per questa GPU"
    }
}

if (-not $installed) {
    if (-not $DryRun) {
        $rc = Invoke-Pip -Py $VenvPy -PipArgs @('install', '--upgrade', 'pip')
        if ($rc -ne 0) { Caution 'aggiornamento di pip non riuscito, uso il pip gia'' presente.' }
    }
    $ok = $false
    foreach ($t in $chain) {
        $spec = Get-BuildSpec $t
        $idx = "https://download.pytorch.org/whl/$($spec.Tag)"
        $pins = @(
            "torch==$($spec.Torch)+$($spec.Tag)",
            "torchaudio==$($spec.Audio)+$($spec.Tag)",
            "torchvision==$($spec.Vision)+$($spec.Tag)"
        )
        if ($DryRun) {
            Note "[dry-run] pip install --index-url $idx $($pins -join ' ')"
            $ok = $true
            $build = $spec
            $index = $idx
            break
        }
        Note "installo torch $($spec.Torch)+$($spec.Tag) (CUDA $($spec.Cuda))..."
        $rc = Invoke-Pip -Py $VenvPy -PipArgs (@('install', '--index-url', $idx) + $pins)
        if ($rc -ne 0) {
            Caution "download interrotto, riprovo con piu' tentativi (riprende da dove si era fermato)..."
            $rc = Invoke-Pip -Py $VenvPy -PipArgs (@('install', '--index-url', $idx) + $pins) -Retries 30
        }
        if ($rc -ne 0) {
            Caution "installazione fallita per $($spec.Tag), riprovo senza suffisso locale..."
            $rc = Invoke-Pip -Py $VenvPy -PipArgs (@('install', '--index-url', $idx, "torch==$($spec.Torch)", "torchaudio==$($spec.Audio)", "torchvision==$($spec.Vision)"))
        }
        $st = Get-TorchState -Py $VenvPy
        if ($st -and $st.version -and $st.version.StartsWith("$($spec.Torch)+")) {
            if ($spec.Tag -eq 'cpu' -or ($st.cuda -eq $spec.Cuda)) {
                $ok = $true
                $build = $spec
                $index = $idx
                $installed = $t
                break
            }
            Caution "torch $($st.version) installato ma CUDA $($st.cuda) invece di $($spec.Cuda): provo un'altra build."
        }
    }
    if (-not $ok) {
        Bad 'Installazione di PyTorch non riuscita.'
        exit 1
    }
}

# --- 5. requirements.txt ------------------------------------------------------
$reqFile = Join-Path $Src 'requirements.txt'
if ($DryRun) {
    Note "[dry-run] pip install -r `"$reqFile`" (con torch $($build.Torch)+$($build.Tag) bloccato)"
} elseif (-not $SkipRequirements -and (Test-Path -LiteralPath $reqFile)) {
    $consFile = Join-Path $env:TEMP "blackbone_torch_constraints_$PID.txt"
    @(
        "torch==$($build.Torch)+$($build.Tag)",
        "torchaudio==$($build.Audio)+$($build.Tag)",
        "torchvision==$($build.Vision)+$($build.Tag)"
    ) | Set-Content -LiteralPath $consFile -Encoding ASCII

    Note 'installo le dipendenze del progetto (requirements.txt)...'
    $rc = Invoke-Pip -Py $VenvPy -PipArgs (@('install', '-q', '-r', $reqFile, '-c', $consFile))
    if ($rc -ne 0) {
        Caution 'installazione con vincoli fallita, riprovo senza vincoli...'
        $rc = Invoke-Pip -Py $VenvPy -PipArgs (@('install', '-q', '-r', $reqFile))
    }
    if ($rc -ne 0) {
        Caution 'alcune dipendenze non sono installate: riprovo una libreria alla volta.'
        $failed = @()
        foreach ($line in (Get-Content -LiteralPath $reqFile)) {
            $pkg = ($line -split '#')[0].Trim()
            if (-not $pkg) { continue }
            $r = Invoke-Pip -Py $VenvPy -PipArgs @('install', '-q', $pkg)
            if ($r -ne 0) { $failed += $pkg }
        }
        if ($failed.Count -gt 0) {
            $rc = 1
            Caution ("librerie non installate: " + ($failed -join ', '))
        } else {
            $rc = 0
        }
    }
    Remove-Item -LiteralPath $consFile -Force -ErrorAction SilentlyContinue
    if ($rc -eq 0) {
        Ok 'dipendenze installate'
    } else {
        Caution 'alcune dipendenze non sono installate: guarda il messaggio di pip qui sopra.'
    }
} elseif ($SkipRequirements) {
    Note 'requirements.txt saltato (-SkipRequirements)'
} else {
    Caution "requirements.txt non trovato in $Src"
}

# --- 5b. ffmpeg ---------------------------------------------------------------
if ($DryRun) {
    Note '[dry-run] scarico ffmpeg in tools\ffmpeg\bin'
} else {
    [void](Install-FFmpeg)
}

# --- 5c. modelli --------------------------------------------------------------
if ($SkipModels) {
    Note 'modelli saltati (-SkipModels)'
} elseif ($DryRun) {
    Note '[dry-run] scarico hubert_base.pt, rmvpe.pt, campplus_cn_common.bin e codice RVC'
} else {
    Say ''
    Say '  --- Modelli di base ---'
    $wantOptional = $WithOptionalModels.IsPresent
    if (-not $WithOptionalModels -and -not $SkipModels) {
        $wantOptional = Ask-YesNo -Question 'Scaricare anche i modelli opzionali (separazione Demucs ~1,3 GB + basi per l''allenamento ~206 MB)?' -Default $true
    }
    $modelsOk = Install-Models -Optional:$wantOptional
    if (-not $modelsOk) {
        Caution "alcuni modelli non sono stati scaricati: l'app puo' continuare a scaricarli dalla scheda 'Scarica modelli'."
    }
}

# --- 6. verifica -------------------------------------------------------------
if ($DryRun) {
    Say ''
    Note 'dry-run completato: nessuna modifica al sistema.'
    exit 0
}
$state = Get-TorchState -Py $VenvPy
if ($state -and $state.version) {
    if ($state.available) {
        Ok "PyTorch $($state.version) - CUDA $($state.cuda) attiva su: $($state.device)"
    } elseif ($build.Tag -eq 'cpu') {
        Ok "PyTorch $($state.version) - build CPU attiva"
    } else {
        Caution "PyTorch $($state.version) installato ma la GPU non e' utilizzabile (driver o GPU non compatibili)."
    }
} else {
    Bad "PyTorch non e' importabile nel venv."
    exit 1
}

Say ''
Ok "Ambiente pronto: $VenvDir"
exit 0
