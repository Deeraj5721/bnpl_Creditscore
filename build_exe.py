"""
Build script for creating BNPL Microservice executable
Run this script to create the EXE file
"""
import os
import subprocess
import sys

def create_exe():
    print("Building BNPL Microservice Executable...")
    print("=" * 50)

    # PyInstaller command with ALL features and UI
    cmd = [
        "pyinstaller",
        "--name=BNPL_Microservice",
        "--onefile",
        "--console",
        # Data folders - MUST include static for UI
        "--add-data=app;app",
        "--add-data=config;config",
        "--add-data=models;models",
        "--add-data=data;data",
        "--add-data=static;static",  # UI files
        # Core imports
        "--hidden-import=uvicorn",
        "--hidden-import=uvicorn.logging",
        "--hidden-import=uvicorn.loops",
        "--hidden-import=uvicorn.loops.auto",
        "--hidden-import=uvicorn.protocols",
        "--hidden-import=uvicorn.protocols.http",
        "--hidden-import=uvicorn.protocols.http.auto",
        "--hidden-import=uvicorn.protocols.websockets",
        "--hidden-import=uvicorn.protocols.websockets.auto",
        "--hidden-import=uvicorn.lifespan",
        "--hidden-import=uvicorn.lifespan.on",
        "--hidden-import=fastapi",
        "--hidden-import=fastapi.staticfiles",
        "--hidden-import=fastapi.responses",
        # ML imports
        "--hidden-import=sklearn",
        "--hidden-import=sklearn.ensemble",
        "--hidden-import=sklearn.tree",
        "--hidden-import=xgboost",
        "--hidden-import=pandas",
        "--hidden-import=numpy",
        "--hidden-import=joblib",
        # PDF processing
        "--hidden-import=pdfplumber",
        "--hidden-import=pdf2image",
        "--hidden-import=PIL",
        "--hidden-import=pytesseract",
        # App modules
        "--hidden-import=app.main",
        "--hidden-import=app.utils",
        "--hidden-import=app.ml_model",
        "--hidden-import=app.rules",
        "--hidden-import=app.hybrid_scorer",
        "--hidden-import=app.unified_extractor",
        "--hidden-import=app.enhanced_ml_scorer",
        "--hidden-import=app.unicode_handler",
        # Additional utilities
        "--hidden-import=python-multipart",
        "--hidden-import=pydantic",
        "--hidden-import=dateutil",
        "--distpath=dist",
        "--workpath=build",
        "--clean",  # Clean build
        "launcher.py"
    ]

    try:
        print("Running PyInstaller...")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        print("Build completed successfully!")
        print(f"Executable created: dist/BNPL_Microservice.exe")
        print(f"File size: {os.path.getsize('dist/BNPL_Microservice.exe') / (1024*1024):.1f} MB")

    except subprocess.CalledProcessError as e:
        print(f"Build failed: {e}")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
    except Exception as e:
        print(f"Unexpected error: {e}")

def create_batch_runner():
    """Create a simple batch file to run the exe"""
    batch_content = '''@echo off
title BNPL Microservice
echo Starting BNPL Eligibility AI Microservice...
echo.
BNPL_Microservice.exe
pause
'''

    with open('dist/run_bnpl.bat', 'w') as f:
        f.write(batch_content)

    print("Created run_bnpl.bat for easy execution")

if __name__ == "__main__":
    print("BNPL Microservice EXE Builder")
    print("Please ensure you have installed: pip install pyinstaller")
    print()

    # Auto-build mode for automated scripts
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--auto':
        print("Auto-build mode enabled")
        create_exe()
        create_batch_runner()
        print("\nBuild process completed!")
        print("Check the 'dist' folder for your executable")
    else:
        response = input("Do you want to proceed with building the EXE? (y/n): ")
        if response.lower() in ['y', 'yes']:
            create_exe()
            create_batch_runner()
            print("\nBuild process completed!")
            print("Check the 'dist' folder for your executable")
        else:
            print("Build cancelled")