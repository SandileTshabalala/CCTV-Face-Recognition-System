#!/usr/bin/env python3
"""
Lightweight launcher for CCTV Face Recognition System
Helps prevent memory issues by setting optimal configurations
"""

import os
import sys
import subprocess

def main():
    # Set environment variables for better memory management
    os.environ['STREAMLIT_SERVER_MAX_UPLOAD_SIZE'] = '50'  # 50MB max upload
    os.environ['STREAMLIT_SERVER_MAX_MESSAGE_SIZE'] = '50'  # 50MB max message
    os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'  # Disable telemetry
    
    # Set OpenCV threading to 1 to prevent memory issues
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    
    print("🚀 Starting CCTV Face Recognition System...")
    print("📊 Memory optimizations enabled")
    print("🔧 OpenCV threading optimized")
    print("📹 Ready for face detection!")
    print("-" * 50)
    
    try:
        # Run Streamlit with optimized settings
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'app.py',
            '--server.maxUploadSize=50',
            '--server.maxMessageSize=50',
            '--browser.gatherUsageStats=false'
        ])
    except KeyboardInterrupt:
        print("\n👋 CCTV System stopped by user")
    except Exception as e:
        print(f"❌ Error starting system: {e}")

if __name__ == "__main__":
    main()
