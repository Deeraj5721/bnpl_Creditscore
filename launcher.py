#!/usr/bin/env python3
"""
BNPL Microservice Launcher
Creates an executable launcher for the FastAPI microservice
"""
import os
import sys
import uvicorn
import webbrowser
import threading
import time
from pathlib import Path

def get_resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller"""
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

def setup_environment():
    """Setup the environment for the BNPL microservice"""
    # Configure UTF-8 encoding for all I/O operations (handles ₹, €, £, ¥, etc.)
    if sys.platform == 'win32':
        # Windows console encoding fix
        os.system('chcp 65001 >nul 2>&1')  # Set console to UTF-8

    # Set Python's default encoding to UTF-8
    os.environ['PYTHONIOENCODING'] = 'utf-8'

    # Reconfigure stdout/stderr to use UTF-8
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

    print("Starting BNPL Eligibility AI Microservice v2.2")
    print("=" * 50)

    # Set working directory to the script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # Add current directory to Python path
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    print(f"Working directory: {os.getcwd()}")

    # Ensure required directories exist
    dirs_to_create = ['models', 'data', 'config']
    for dir_name in dirs_to_create:
        os.makedirs(dir_name, exist_ok=True)
        print(f"Directory '{dir_name}' ready")

def open_browser_delayed():
    """Open browser after a delay to ensure server is running"""
    time.sleep(3)
    try:
        webbrowser.open('http://localhost:8000/')
        print("Opening web UI in browser...")
    except:
        print("Manual access: http://localhost:8000/")

def main():
    """Main launcher function"""
    try:
        setup_environment()

        print("\nInitializing AI/ML components...")

        # Start browser opening in background
        browser_thread = threading.Thread(target=open_browser_delayed, daemon=True)
        browser_thread.start()

        print("\nBNPL Microservice Starting...")
        print("Web UI: http://localhost:8000/")
        print("API Documentation: http://localhost:8000/docs")
        print("Press Ctrl+C to stop the server")
        print("=" * 50)

        # Import and start the FastAPI app
        from app.main import app

        # Run the server
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            reload=False,  # Disable reload for exe
            log_level="info"
        )

    except KeyboardInterrupt:
        print("\nBNPL Microservice stopped by user")
    except Exception as e:
        print(f"\nError starting microservice: {e}")
        print("Please check the logs above for details")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()