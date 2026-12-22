param([string]$Dest)
$ErrorActionPreference = 'Continue'
$Dest = (Resolve-Path $Dest).Path
Write-Host ""
Write-Host "Disinstallazione di BlackBone AI da: $Dest"
$ans = Read-Host "Confermi? (S/N)"
if ($ans -notmatch '^[sSyY]') { Write-Host "Annullato."; exit 0 }
$keep = Read-Host "Vuoi CONSERVARE i modelli vocali e le cover create? (S/N)"
Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Dest*" } | Stop-Process -Force -ErrorAction SilentlyContinue
$desk = [Environment]::GetFolderPath('Desktop')
Remove-Item (Join-Path $desk 'BlackBone AI.lnk') -Force -ErrorAction SilentlyContinue
Remove-Item (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\BlackBone AI.lnk') -Force -ErrorAction SilentlyContinue
if ($keep -match '^[sSyY]') {
    Get-ChildItem $Dest -Force | Where-Object { $_.Name -notin @('backend') } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    $b = Join-Path $Dest 'backend'
    Get-ChildItem $b -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin @('models', 'storage') } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "Fatto. Modelli e cover sono rimasti in: $b"
} else {
    Set-Location $env:TEMP
    Remove-Item $Dest -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "Fatto. Tutto e' stato rimosso."
}
