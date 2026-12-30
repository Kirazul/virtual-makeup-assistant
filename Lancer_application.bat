@echo off
setlocal
title Virtual Makeup Assistant
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "VENV=.venv\Scripts\python.exe"

if exist "%VENV%" goto installer

echo Premier lancement : preparation de l'environnement Python...
py -3.12 -m venv .venv 2>nul
if exist "%VENV%" goto installer
py -3.11 -m venv .venv 2>nul
if exist "%VENV%" goto installer
python -m venv .venv
if exist "%VENV%" goto installer
echo.
echo Python est introuvable. Installez Python 3.11 ou 3.12 : https://www.python.org/downloads/
goto erreur

:installer
rem On reinstalle seulement si requirements.txt a change
fc /b requirements.txt .venv\installe.txt >nul 2>&1
if not errorlevel 1 goto lancer
echo Installation des bibliotheques : quelques minutes, une seule fois...
rem Un pip recent reprend un telechargement interrompu au lieu de recommencer
"%VENV%" -m pip install -q --timeout 30 --upgrade pip
set ESSAI=0
:essayer
set /a ESSAI+=1
"%VENV%" -m pip install --timeout 30 --retries 10 --prefer-binary -r requirements.txt
if not errorlevel 1 goto installe
if %ESSAI% geq 3 goto erreur
echo Connexion interrompue : nouvel essai...
goto essayer

:installe
copy /y requirements.txt .venv\installe.txt >nul

:lancer
echo.
echo Demarrage de l'interface : le navigateur va s'ouvrir tout seul.
echo Gardez cette fenetre ouverte. Pour arreter : fermez-la.
echo.
cd src
"..\%VENV%" app.py
if errorlevel 1 goto erreur
exit /b 0

:erreur
echo.
echo Le lancement a echoue. Lisez le message ci-dessus.
pause
exit /b 1
