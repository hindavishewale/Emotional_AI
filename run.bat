@echo off
REM EmotionAI Project - Windows Batch Script
REM Easy commands for setup, training, and demo

:menu
cls
echo ============================================================
echo           EMOTIONAI PROJECT - MAIN MENU
echo ============================================================
echo.
echo [1] Install Dependencies
echo [2] Test System
echo [3] Preprocess Audio (MFCC)
echo [4] Train Audio Model (MFCC)
echo [5] Preprocess Audio (Spectrogram)
echo [6] Train Audio Model (CNN)
echo [7] Test Audio Prediction
echo [8] Test Text Model
echo [9] Run Interactive Demo
echo [0] Exit
echo.
echo ============================================================
set /p choice="Enter your choice (0-9): "

if "%choice%"=="1" goto install
if "%choice%"=="2" goto test
if "%choice%"=="3" goto preprocess_mfcc
if "%choice%"=="4" goto train_mfcc
if "%choice%"=="5" goto preprocess_cnn
if "%choice%"=="6" goto train_cnn
if "%choice%"=="7" goto test_audio
if "%choice%"=="8" goto test_text
if "%choice%"=="9" goto demo
if "%choice%"=="0" goto end
goto menu

:install
cls
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Installation complete!
pause
goto menu

:test
cls
echo Running system tests...
python test_system.py
pause
goto menu

:preprocess_mfcc
cls
echo Preprocessing audio with MFCC...
cd src
python preprocess_audio_mfcc.py
cd ..
echo.
echo Preprocessing complete!
pause
goto menu

:train_mfcc
cls
echo Training MFCC model...
cd src
python train_audio_mfcc.py
cd ..
echo.
echo Training complete!
pause
goto menu

:preprocess_cnn
cls
echo Preprocessing audio with Spectrogram...
cd src
python preprocess_audio_spectrogram.py
cd ..
echo.
echo Preprocessing complete!
pause
goto menu

:train_cnn
cls
echo Training CNN model...
cd src
python train_audio_cnn.py
cd ..
echo.
echo Training complete!
pause
goto menu

:test_audio
cls
echo Testing audio prediction...
echo.
set /p audiofile="Enter audio file path: "
cd src
python predict_audio.py "%audiofile%" mfcc
cd ..
pause
goto menu

:test_text
cls
echo Testing text model...
echo.
set /p textinput="Enter text: "
cd src
python text_model.py "%textinput%"
cd ..
pause
goto menu

:demo
cls
echo Starting interactive demo...
cd src
python run_multimodal_demo.py interactive
cd ..
pause
goto menu

:end
cls
echo Thank you for using EmotionAI Project!
echo.
exit
