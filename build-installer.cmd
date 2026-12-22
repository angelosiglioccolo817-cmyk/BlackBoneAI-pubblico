@echo off
REM Builder dell'installer di BlackBone AI: chiede la versione e crea
REM dist\BlackBoneAI-Installer-<versione>.exe dal codice attuale del progetto.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-installer.ps1" %*
if errorlevel 1 (
    echo.
    echo Build NON riuscita: leggi il messaggio qui sopra.
) else (
    echo.
    echo Build completata: trovi l'eseguibile nella cartella dist.
)
pause
