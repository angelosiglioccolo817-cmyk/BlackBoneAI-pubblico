@echo off
chcp 65001 >nul
setlocal
set "APP=%~dp0"
if "%APP:~-1%"=="\" set "APP=%APP:~0,-1%"
echo.
echo  Disinstallazione di BlackBone AI
echo  ---------------------------------
choice /C SN /M "Vuoi davvero rimuovere BlackBone AI"
if errorlevel 2 exit /b
set "KEEP="
choice /C SN /M "Vuoi conservare le tue voci e le cover create (le copio in Documenti\BlackBoneAI-dati)"
if errorlevel 2 goto go
set "KEEP=%USERPROFILE%\Documents\BlackBoneAI-dati"
mkdir "%KEEP%" 2>nul
if exist "%APP%\backend\models\rvc" xcopy "%APP%\backend\models\rvc" "%KEEP%\voci\" /E /I /Y /Q >nul
if exist "%APP%\backend\storage\output" xcopy "%APP%\backend\storage\output" "%KEEP%\cover\" /E /I /Y /Q >nul
echo  Dati salvati in %KEEP%
:go
powershell -NoProfile -Command "foreach($f in 'Desktop','Programs'){ Remove-Item (Join-Path ([Environment]::GetFolderPath($f)) 'BlackBone AI.lnk') -ErrorAction SilentlyContinue }"
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\BlackBoneAI" /f >nul 2>&1
echo  Rimuovo i file...
start "" /b cmd /c "ping -n 3 127.0.0.1 >nul & rmdir /s /q "%APP%""
exit /b
