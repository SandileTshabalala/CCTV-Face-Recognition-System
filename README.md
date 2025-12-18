# 📹 CCTV Face Recognition System

A real-time face recognition system that uses your Android phone as a CCTV camera via IP Webcam. The system can detect and recognize faces from known persons, log matches with confidence levels, and provide a comprehensive dashboard for monitoring.

## 🚀 Features

- **Live CCTV Feed**: Stream video from your Android phone using IP Webcam
- **Real-time Face Recognition**: Detect and recognize faces against a database of known persons
- **Match Logging**: Automatically log all face matches with timestamps and confidence scores
- **Known Faces Management**: Easy upload and management of known person photos
- **Manual Search**: Upload photos to search for matches against known faces
- **Statistics Dashboard**: View match statistics and recent activity
- **Auto-capture Mode**: Continuous monitoring with automatic frame capture

## 📋 Prerequisites

- **Android Phone** with IP Webcam Pro app
- **Python 3.8+**
- **Same WiFi Network** for phone and computer

## 🛠️ Installation

1. **Clone or download this repository**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up IP Webcam on your Android phone**:
   - Download "IP Webcam Pro" from Google Play Store
   - Open the app and configure settings (720p recommended)
   - Start the server
   - Note the IP address (e.g., 192.168.1.100:8080)

## 🎯 Usage

1. **Start the application**:
   ```bash
   streamlit run app.py
   ```

2. **Configure IP Webcam URL**:
   - Enter your phone's IP Webcam URL in the sidebar
   - Format: `http://[PHONE_IP]:8080/video`

3. **Add Known Faces**:
   - Go to "Known Faces" tab
   - Upload clear photos of people you want to recognize
   - Enter their names and save

4. **Start Monitoring**:
   - Go to "Live Feed" tab
   - Click "Capture Frame" or enable "Auto Capture"
   - System will automatically detect and log any matches

## 📁 Project Structure

```
Demo/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── known_faces/          # Directory for known person photos
├── captured_frames/      # Directory for captured frames
├── match_logs.json       # JSON file storing match logs
└── prompt.txt           # Original requirements
```

## 🔧 Configuration

### IP Webcam URL Examples:
- Basic: `http://192.168.1.100:8080/video`
- With authentication: `http://username:password@192.168.1.100:8080/video`

### Tips for Better Performance:
- Use good lighting conditions
- Position phone at eye level
- Ensure stable WiFi connection
- Keep phone plugged in for continuous operation
- Use clear, front-facing photos for known faces

## 📊 Features Overview

### Live Feed Tab
- Real-time frame capture from IP Webcam
- Automatic face detection and recognition
- Visual indicators for matches
- Auto-capture mode for continuous monitoring

### Known Faces Tab
- Upload and manage photos of known persons
- Automatic face encoding generation
- Visual gallery of all known faces

### Match Logs Tab
- Complete history of all face matches
- Confidence scores and timestamps
- Captured frame previews
- Statistical charts

### Search Person Tab
- Manual photo upload for face matching
- Instant search against known faces database
- Confidence scoring for matches

### Setup Guide Tab
- Step-by-step IP Webcam configuration
- Troubleshooting tips
- Connection testing tool

## 🚨 Security & Privacy

- All data is stored locally on your machine
- No external services or cloud storage used
- Face encodings are generated and stored locally
- Captured frames are saved in the `captured_frames/` directory

## 🐛 Troubleshooting

### Common Issues:

1. **Cannot connect to IP Webcam**:
   - Ensure phone and computer are on same WiFi
   - Check the IP address in IP Webcam app
   - Try accessing URL in web browser first

2. **Face recognition not working**:
   - Ensure good lighting conditions
   - Use clear, front-facing photos for known faces
   - Check that faces are properly detected (green rectangles)

3. **Performance issues**:
   - Reduce video quality in IP Webcam app
   - Close other applications using camera
   - Ensure stable network connection

## 📝 Dependencies

- **streamlit**: Web application framework
- **opencv-python**: Computer vision and image processing
- **face-recognition**: Face detection and recognition
- **numpy**: Numerical computing
- **Pillow**: Image processing
- **requests**: HTTP requests

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the system.

## 📄 License

This project is open source and available under the MIT License.
