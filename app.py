import streamlit as st
import cv2
import numpy as np
import face_recognition
import os
import json
import datetime
from PIL import Image
import requests
import time
import threading
from collections import defaultdict

# Configuration
KNOWN_FACES_DIR = "known_faces"
CAPTURED_FRAMES_DIR = "captured_frames"
LOGS_FILE = "match_logs.json"
IP_WEBCAM_URL = "http://192.168.88.153:8080/video"  # Default IP Webcam URL

# Global variables
if 'known_face_encodings' not in st.session_state:
    st.session_state.known_face_encodings = []
if 'known_face_names' not in st.session_state:
    st.session_state.known_face_names = []
if 'match_logs' not in st.session_state:
    st.session_state.match_logs = []
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False
if 'latest_frame' not in st.session_state:
    st.session_state.latest_frame = None
if 'recent_matches' not in st.session_state:
    st.session_state.recent_matches = []
if 'last_match_time' not in st.session_state:
    st.session_state.last_match_time = None
if 'continuous_monitoring' not in st.session_state:
    st.session_state.continuous_monitoring = False
if 'location_lat' not in st.session_state:
    st.session_state.location_lat = None
if 'location_lon' not in st.session_state:
    st.session_state.location_lon = None
if 'location_name' not in st.session_state:
    st.session_state.location_name = "Unknown Location"

class CCTVFaceRecognition:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.match_logs = []
        self.load_known_faces()
        self.load_logs()
    
    def load_known_faces(self):
        """Load known faces from the known_faces directory"""
        if not os.path.exists(KNOWN_FACES_DIR):
            os.makedirs(KNOWN_FACES_DIR)
            return
        
        self.known_face_encodings = []
        self.known_face_names = []
        
        for filename in os.listdir(KNOWN_FACES_DIR):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                # Load image
                image_path = os.path.join(KNOWN_FACES_DIR, filename)
                image = face_recognition.load_image_file(image_path)
                
                # Get face encoding
                face_encodings = face_recognition.face_encodings(image)
                if face_encodings:
                    self.known_face_encodings.append(face_encodings[0])
                    # Use filename without extension as name
                    name = os.path.splitext(filename)[0]
                    self.known_face_names.append(name)
        
        # Update session state
        st.session_state.known_face_encodings = self.known_face_encodings
        st.session_state.known_face_names = self.known_face_names
    
    def load_logs(self):
        """Load match logs from JSON file"""
        if os.path.exists(LOGS_FILE):
            try:
                with open(LOGS_FILE, 'r') as f:
                    self.match_logs = json.load(f)
                st.session_state.match_logs = self.match_logs
            except:
                self.match_logs = []
                st.session_state.match_logs = []
    
    def save_logs(self):
        """Save match logs to JSON file"""
        with open(LOGS_FILE, 'w') as f:
            json.dump(self.match_logs, f, indent=2)
    
    def log_match(self, name, confidence, frame_path, location_data=None):
        """Log a face match with location data"""
        log_entry = {
            'timestamp': datetime.datetime.now().isoformat(),
            'name': name,
            'confidence': confidence,
            'frame_path': frame_path,
            'location': location_data or {
                'name': st.session_state.get('location_name', 'Unknown Location'),
                'latitude': st.session_state.get('location_lat'),
                'longitude': st.session_state.get('location_lon')
            }
        }
        self.match_logs.append(log_entry)
        st.session_state.match_logs = self.match_logs
        self.save_logs()
    
    def detect_ears(self, frame):
        """Detect ears in the frame using OpenCV cascade classifiers"""
        try:
            # Convert to grayscale for ear detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
            
            # Detect profile faces (which often show ears)
            profiles = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            ear_regions = []
            for (x, y, w, h) in profiles:
                # Left ear (when person faces right)
                left_ear_x = x + int(w * 0.1)
                left_ear_y = y + int(h * 0.3)
                left_ear_w = int(w * 0.2)
                left_ear_h = int(h * 0.3)
                
                # Right ear (when person faces left)
                right_ear_x = x + int(w * 0.7)
                right_ear_y = y + int(h * 0.3)
                right_ear_w = int(w * 0.2)
                right_ear_h = int(h * 0.3)
                
                ear_regions.extend([
                    (left_ear_x, left_ear_y, left_ear_w, left_ear_h),
                    (right_ear_x, right_ear_y, right_ear_w, right_ear_h)
                ])
            
            return ear_regions
        except Exception as e:
            print(f"Error in ear detection: {e}")
            return []
    
    def detect_all_angles(self, rgb_frame):
        """Detect faces from all angles including profile views"""
        all_face_locations = []
        
        try:
            # 1. Standard frontal face detection
            frontal_faces = face_recognition.face_locations(rgb_frame, model="hog")
            all_face_locations.extend([(loc, 'frontal') for loc in frontal_faces])
            
            # 2. Profile face detection using OpenCV
            gray = cv2.cvtColor(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
            
            # Profile face cascade
            profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
            profiles = profile_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            # Convert OpenCV format to face_recognition format
            for (x, y, w, h) in profiles:
                # Convert (x, y, w, h) to (top, right, bottom, left)
                top, right, bottom, left = y, x + w, y + h, x
                all_face_locations.append(((top, right, bottom, left), 'profile'))
            
            # 3. Rotated face detection (for tilted heads)
            for angle in [-15, 15, -30, 30]:  # Try different rotation angles
                try:
                    # Rotate image
                    height, width = rgb_frame.shape[:2]
                    center = (width // 2, height // 2)
                    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated = cv2.warpAffine(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR), rotation_matrix, (width, height))
                    rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
                    
                    # Detect faces in rotated image
                    rotated_faces = face_recognition.face_locations(rotated_rgb, model="hog")
                    
                    # Transform coordinates back to original orientation
                    for face_loc in rotated_faces:
                        top, right, bottom, left = face_loc
                        # Simple coordinate transformation (approximate)
                        center_x, center_y = (left + right) // 2, (top + bottom) // 2
                        
                        # Apply inverse rotation (approximate)
                        cos_a = np.cos(np.radians(-angle))
                        sin_a = np.sin(np.radians(-angle))
                        
                        new_x = int((center_x - width//2) * cos_a - (center_y - height//2) * sin_a + width//2)
                        new_y = int((center_x - width//2) * sin_a + (center_y - height//2) * cos_a + height//2)
                        
                        # Reconstruct face location
                        face_width = right - left
                        face_height = bottom - top
                        
                        transformed_face = (
                            max(0, new_y - face_height//2),  # top
                            min(width, new_x + face_width//2),  # right
                            min(height, new_y + face_height//2),  # bottom
                            max(0, new_x - face_width//2)  # left
                        )
                        
                        all_face_locations.append((transformed_face, f'rotated_{angle}'))
                except:
                    continue
            
            return all_face_locations
        except Exception as e:
            print(f"Error in all-angles detection: {e}")
            return []
    
    def process_frame(self, frame, confidence_threshold=0.6, show_all_faces=False, detect_reflections=True, detect_ears=False, detect_all_angles=False):
        """Process a single frame for face recognition with enhanced detection"""
        try:
            # Resize frame if too large to save memory
            height, width = frame.shape[:2]
            if width > 800:
                scale = 800 / width
                new_width = int(width * scale)
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Choose detection method based on settings
            if detect_all_angles:
                # Use comprehensive all-angles detection
                face_locations_with_types = self.detect_all_angles(rgb_frame)
                face_locations = [loc for loc, _ in face_locations_with_types]
                face_types = [face_type for _, face_type in face_locations_with_types]
            else:
                # Standard face detection
                if detect_reflections:
                    face_locations = face_recognition.face_locations(rgb_frame, model="hog", number_of_times_to_upsample=1)
                else:
                    face_locations = face_recognition.face_locations(rgb_frame, model="hog")
                face_types = ['frontal'] * len(face_locations)
            
            # Detect ears if enabled
            ear_regions = []
            if detect_ears:
                ear_regions = self.detect_ears(frame)
                
                # Draw ear regions
                for (x, y, w, h) in ear_regions:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)  # Magenta for ears
                    cv2.putText(frame, "Ear", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        
        except Exception as e:
            print(f"Error in face detection: {e}")
            return frame, []
            
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        matches_found = []
        
        for i, (face_encoding, face_location) in enumerate(zip(face_encodings, face_locations)):
            top, right, bottom, left = face_location
            face_type = face_types[i] if i < len(face_types) else 'unknown'
            
            # Show all faces if requested (even unknown ones)
            if show_all_faces:
                color = (128, 128, 128) if face_type == 'frontal' else (64, 128, 255)  # Different colors for different angles
                cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
                cv2.putText(frame, f"Unknown ({face_type})", (left, top - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Compare with known faces
            if len(self.known_face_encodings) > 0:
                matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                
                if matches and len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = self.known_face_names[best_match_index]
                        confidence = 1 - face_distances[best_match_index]
                        
                        # Only include matches above threshold
                        if confidence >= confidence_threshold:
                            # Draw rectangle around face with color based on confidence and detection type
                            if confidence > 0.8:
                                color = (0, 255, 0)  # Green for high confidence
                                thickness = 3
                            elif confidence > 0.6:
                                color = (0, 255, 255)  # Yellow for medium confidence
                                thickness = 2
                            else:
                                color = (0, 165, 255)  # Orange for low confidence
                                thickness = 2
                            
                            # Adjust color based on detection type
                            if face_type == 'profile':
                                color = tuple(max(0, c - 50) for c in color)  # Darker for profile
                            elif 'rotated' in face_type:
                                color = (color[0], max(0, color[1] - 30), color[2])  # Adjust for rotated
                            
                            cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
                            
                            # Add detection type and confidence indicator
                            detection_info = ""
                            if face_type == 'profile':
                                detection_info = " (Profile)"
                            elif 'rotated' in face_type:
                                angle = face_type.split('_')[1]
                                detection_info = f" (Tilted {angle}°)"
                            elif detect_reflections and face_type == 'frontal':
                                # Simple heuristic for reflection detection
                                face_width = right - left
                                face_height = bottom - top
                                if face_width < 50 or face_height < 50:
                                    detection_info = " (Screen/Mirror?)"
                            
                            label = f"{name} ({confidence:.2f}){detection_info}"
                            cv2.putText(frame, label, (left, top - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                            
                            matches_found.append({
                                'name': name,
                                'confidence': confidence,
                                'location': face_location,
                                'detection_type': face_type,
                                'has_ears': len(ear_regions) > 0
                            })
        
        return frame, matches_found
    
    def capture_from_ip_webcam(self, url):
        """Capture frames from IP Webcam"""
        import gc  # Garbage collection
        
        try:
            # Try different URL formats
            urls_to_try = [
                url,
                url.replace('/video', '/shot.jpg'),  # Still image endpoint
                url + '/shot.jpg' if not url.endswith('/video') else url.replace('/video', '/shot.jpg')
            ]
            
            for test_url in urls_to_try:
                try:
                    if test_url.endswith('.jpg'):
                        # Use requests for JPEG endpoint
                        import requests
                        response = requests.get(test_url, timeout=5)
                        if response.status_code == 200:
                            # Convert to OpenCV format
                            img_array = np.frombuffer(response.content, np.uint8)
                            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                            if frame is not None:
                                return frame, None
                    else:
                        # Use OpenCV for video stream
                        cap = cv2.VideoCapture(test_url)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer
                        cap.set(cv2.CAP_PROP_TIMEOUT, 5000)  # 5 second timeout
                        
                        if cap.isOpened():
                            ret, frame = cap.read()
                            cap.release()
                            if ret and frame is not None:
                                return frame, None
                        cap.release()
                except Exception as e:
                    continue
            
            return None, f"Could not connect to IP Webcam at {url}. Please check: 1) IP Webcam app is running 2) Phone and computer are on same WiFi 3) URL format is correct"
            
        except Exception as e:
            return None, f"Connection error: {str(e)}"
        finally:
            # Force garbage collection to free memory
            gc.collect()
    
    def cleanup_old_frames(self, days_to_keep=7):
        """Remove frames older than specified days"""
        try:
            if not os.path.exists(CAPTURED_FRAMES_DIR):
                return 0
            
            cutoff_time = datetime.datetime.now() - datetime.timedelta(days=days_to_keep)
            deleted_count = 0
            
            for filename in os.listdir(CAPTURED_FRAMES_DIR):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(CAPTURED_FRAMES_DIR, filename)
                    file_time = datetime.datetime.fromtimestamp(os.path.getctime(filepath))
                    
                    if file_time < cutoff_time:
                        try:
                            os.remove(filepath)
                            deleted_count += 1
                        except:
                            continue
            
            return deleted_count
        except Exception as e:
            print(f"Error during cleanup: {e}")
            return 0
    
    def extract_face_from_frame(self, frame, face_location):
        """Extract face region from frame based on face location"""
        try:
            top, right, bottom, left = face_location
            # Add some padding around the face
            padding = 20
            height, width = frame.shape[:2]
            
            # Ensure coordinates are within frame bounds
            top = max(0, top - padding)
            left = max(0, left - padding)
            bottom = min(height, bottom + padding)
            right = min(width, right + padding)
            
            # Extract face region
            face_image = frame[top:bottom, left:right]
            return face_image
        except Exception as e:
            print(f"Error extracting face: {e}")
            return None
    
    def get_known_face_image(self, name):
        """Get the original image file for a known face"""
        try:
            # Try different possible filenames
            possible_files = [
                f"{name}.jpg", f"{name}.jpeg", f"{name}.png",
                f"{name.replace(' ', '_')}.jpg", 
                f"{name.replace(' ', '_')}.jpeg", 
                f"{name.replace(' ', '_')}.png"
            ]
            
            for filename in possible_files:
                filepath = os.path.join(KNOWN_FACES_DIR, filename)
                if os.path.exists(filepath):
                    # Load and return the image
                    image = cv2.imread(filepath)
                    return image, filepath
            
            return None, None
        except Exception as e:
            print(f"Error loading known face image: {e}")
            return None, None
    
    def save_frame(self, frame, prefix="frame"):
        """Save frame to captured_frames directory"""
        if not os.path.exists(CAPTURED_FRAMES_DIR):
            os.makedirs(CAPTURED_FRAMES_DIR)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{timestamp}.jpg"
        filepath = os.path.join(CAPTURED_FRAMES_DIR, filename)
        
        cv2.imwrite(filepath, frame)
        return filepath

def main():
    st.set_page_config(
        page_title="CCTV Face Recognition System",
        page_icon="📹",
        layout="wide"
    )
    
    st.title("📹 CCTV Face Recognition System")
    st.markdown("Real-time face recognition using phone as CCTV camera")
    
    # Initialize the system
    cctv_system = CCTVFaceRecognition()
    
    # Sidebar for configuration
    st.sidebar.header("⚙️ Configuration")
    
    # IP Webcam URL input
    webcam_url = st.sidebar.text_input(
        "IP Webcam URL", 
        value=IP_WEBCAM_URL,
        help="Enter your phone's IP Webcam URL (e.g., http://192.168.1.100:8080/video)"
    )
    
    # Detection settings
    st.sidebar.markdown("---")
    st.sidebar.header("🔧 Detection Settings")
    
    confidence_threshold = st.sidebar.slider(
        "Minimum Confidence Threshold",
        min_value=0.3,
        max_value=0.9,
        value=0.6,
        step=0.05,
        help="Higher values = more strict matching"
    )
    
    detect_in_reflections = st.sidebar.checkbox(
        "🪞 Detect faces in mirrors/reflections",
        value=True,
        help="Enable detection of faces in mirrors, screens, photos"
    )
    
    show_all_faces = st.sidebar.checkbox(
        "👥 Show all detected faces",
        value=False,
        help="Draw rectangles around all faces, not just known ones"
    )
    
    # Enhanced detection options
    st.sidebar.markdown("---")
    st.sidebar.header("🤖 Enhanced Detection")
    
    detect_all_angles = st.sidebar.checkbox(
        "🔄 All-angles detection",
        value=False,
        help="Detect faces from all angles: frontal, profile, tilted heads (slower but more comprehensive)"
    )
    
    detect_ears = st.sidebar.checkbox(
        "👂 Ear detection",
        value=False,
        help="Detect and highlight ears in profile views"
    )
    
    if detect_all_angles or detect_ears:
        st.sidebar.info("⚠️ Enhanced detection modes may be slower but more accurate")
    
    # Location settings
    st.sidebar.markdown("---")
    st.sidebar.header("📍 Location Settings")
    
    location_name = st.sidebar.text_input(
        "Location Name",
        value=st.session_state.location_name,
        placeholder="e.g., Main Entrance, Office, Home"
    )
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        location_lat = st.sidebar.number_input(
            "Latitude",
            value=st.session_state.location_lat if st.session_state.location_lat else 0.0,
            format="%.6f",
            help="GPS latitude coordinate"
        )
    with col2:
        location_lon = st.sidebar.number_input(
            "Longitude", 
            value=st.session_state.location_lon if st.session_state.location_lon else 0.0,
            format="%.6f",
            help="GPS longitude coordinate"
        )
    
    # Update session state
    st.session_state.location_name = location_name
    st.session_state.location_lat = location_lat if location_lat != 0.0 else None
    st.session_state.location_lon = location_lon if location_lon != 0.0 else None
    
    # Continuous monitoring settings
    st.sidebar.markdown("---")
    st.sidebar.header("🔄 Live Monitoring")
    
    continuous_monitoring = st.sidebar.checkbox(
        "🟢 Enable Continuous Monitoring",
        value=st.session_state.continuous_monitoring,
        help="Automatically capture and analyze frames every few seconds"
    )
    
    if continuous_monitoring:
        monitoring_interval = st.sidebar.slider(
            "Monitoring Interval (seconds)",
            min_value=1,
            max_value=10,
            value=3,
            help="How often to capture and analyze frames"
        )
        
        # Storage management options
        st.sidebar.subheader("💾 Storage Management")
        
        storage_mode = st.sidebar.selectbox(
            "Frame Storage Mode",
            options=[
                "matches_only",
                "all_frames", 
                "high_confidence_only",
                "no_frames"
            ],
            format_func=lambda x: {
                "matches_only": "🎯 Only save frames with matches",
                "all_frames": "📷 Save all captured frames",
                "high_confidence_only": "⭐ Only high confidence matches (>60%)",
                "no_frames": "🚫 Don't save any frames"
            }[x],
            index=0,
            help="Choose how frames should be saved to manage storage"
        )
        
        # Auto-cleanup options
        enable_cleanup = st.sidebar.checkbox(
            "🗑️ Auto-cleanup old frames",
            value=False,
            help="Automatically delete old frames to save space"
        )
        
        if enable_cleanup:
            cleanup_days = st.sidebar.slider(
                "Keep frames for (days)",
                min_value=1,
                max_value=30,
                value=7,
                help="Automatically delete frames older than this"
            )
        else:
            cleanup_days = 7
        
        # For backward compatibility
        auto_save_matches = storage_mode in ["matches_only", "all_frames", "high_confidence_only"]
    else:
        monitoring_interval = 3
        auto_save_matches = True
    
    st.session_state.continuous_monitoring = continuous_monitoring
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📹 Live Feed", "👥 Known Faces", "📊 Match Logs", "🔍 Search Person", "📱 Setup Guide"])
    
    with tab1:
        st.header("Live CCTV Feed")
        
        # Alert Dashboard - Always visible at top
        alert_container = st.container()
        with alert_container:
            if st.session_state.recent_matches:
                st.markdown("### 🚨 RECENT ALERTS")
                
                # Show last 3 matches
                for match in st.session_state.recent_matches[-3:]:
                    alert_time = match.get('time', 'Unknown')
                    confidence = match.get('confidence', 0)
                    name = match.get('name', 'Unknown')
                    location = match.get('location', 'Unknown Location')
                    
                    # Convert to percentage
                    confidence_percent = confidence * 100
                    
                    if confidence > 0.6:
                        st.error(f"🚨 **HIGH CONFIDENCE**: {name} - {confidence_percent:.1f}% Match at {location} ({alert_time})")
                    else:
                        st.warning(f"⚠️ **POSSIBLE MATCH**: {name} - {confidence_percent:.1f}% Match at {location} ({alert_time})")
                
                # Clear alerts button
                if st.button("🗑️ Clear Alerts"):
                    st.session_state.recent_matches = []
                    st.rerun()
            else:
                st.info("🟢 **SYSTEM ACTIVE** - No recent detections")
        
        st.markdown("---")
        
        col1, col2 = st.columns([3, 1])
        
        with col2:
            # Continuous monitoring controls
            if continuous_monitoring:
                st.success("🟢 **LIVE MONITORING ACTIVE**")
                st.info(f"🕒 Interval: {monitoring_interval}s")
                st.info(f"📍 Location: {location_name}")
                
                if st.button("⏸️ Stop Monitoring", type="secondary"):
                    st.session_state.continuous_monitoring = False
                    st.rerun()
            else:
                st.info("⏹️ **MONITORING STOPPED**")
                if st.button("▶️ Start Continuous Monitoring", type="primary"):
                    st.session_state.continuous_monitoring = True
                    st.rerun()
            
            st.markdown("---")
            
            # Manual capture button (always available)
            if st.button("📸 Manual Capture", disabled=continuous_monitoring):
                frame, error = cctv_system.capture_from_ip_webcam(webcam_url)
                if frame is not None:
                    processed_frame, matches = cctv_system.process_frame(
                        frame.copy(), 
                        confidence_threshold=confidence_threshold,
                        show_all_faces=show_all_faces,
                        detect_reflections=detect_in_reflections,
                        detect_ears=detect_ears,
                        detect_all_angles=detect_all_angles
                    )
                    
                    frame_path = cctv_system.save_frame(processed_frame, "manual_capture")
                    
                    # Process matches
                    for match in matches:
                        cctv_system.log_match(match['name'], match['confidence'], frame_path)
                        
                        current_time = datetime.datetime.now().strftime("%H:%M:%S")
                        recent_match = {
                            'name': match['name'],
                            'confidence': match['confidence'],
                            'time': current_time,
                            'timestamp': datetime.datetime.now().isoformat(),
                            'location': location_name
                        }
                        st.session_state.recent_matches.append(recent_match)
                        st.session_state.last_match_time = current_time
                        
                        if len(st.session_state.recent_matches) > 10:
                            st.session_state.recent_matches = st.session_state.recent_matches[-10:]
                        
                        # Calculate percentage confidence
                        confidence_percent = match['confidence'] * 100
                        
                        if match['confidence'] > 0.6:
                            st.error(f"🚨🚨 HIGH CONFIDENCE MATCH! 🚨🚨")
                            st.error(f"👤 **{match['name']}** - {confidence_percent:.1f}% Match at {location_name}")
                            st.balloons()
                        else:
                            st.warning(f"⚠️ POSSIBLE MATCH: {match['name']} - {confidence_percent:.1f}% at {location_name}")
                        
                        st.info(f"🕒 Time: {current_time} | 📍 {location_name}")
                        
                        # Show quick side-by-side comparison for high confidence matches
                        if match['confidence'] > 0.7:
                            st.markdown("**🖼️ Quick Visual Verification:**")
                            comp_col1, comp_col2 = st.columns([1, 1])
                            
                            with comp_col1:
                                # Extract face from current frame
                                if 'location' in match:
                                    face_img = cctv_system.extract_face_from_frame(processed_frame, match['location'])
                                    if face_img is not None:
                                        face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                                        face_pil = Image.fromarray(face_rgb)
                                        st.image(face_pil, caption="Detected Face", width=150)
                            
                            with comp_col2:
                                # Show known face
                                known_img, _ = cctv_system.get_known_face_image(match['name'])
                                if known_img is not None:
                                    known_rgb = cv2.cvtColor(known_img, cv2.COLOR_BGR2RGB)
                                    known_pil = Image.fromarray(known_rgb)
                                    st.image(known_pil, caption=f"Known: {match['name']}", width=150)
                    
                    st.session_state.latest_frame = processed_frame
                    
                    if not matches:
                        st.success("✅ No known faces detected")
                else:
                    st.error(f"Error: {error}")
            
            # Continuous monitoring logic
            if continuous_monitoring:
                # Auto-refresh based on monitoring interval
                time.sleep(monitoring_interval)
                
                # Capture and process frame automatically
                frame, error = cctv_system.capture_from_ip_webcam(webcam_url)
                if frame is not None:
                    processed_frame, matches = cctv_system.process_frame(
                        frame.copy(), 
                        confidence_threshold=confidence_threshold,
                        show_all_faces=show_all_faces,
                        detect_reflections=detect_in_reflections,
                        detect_ears=detect_ears,
                        detect_all_angles=detect_all_angles
                    )
                    
                    # Smart storage based on selected mode
                    frame_path = None
                    should_save = False
                    
                    if storage_mode == "all_frames":
                        should_save = True
                    elif storage_mode == "matches_only" and matches:
                        should_save = True
                    elif storage_mode == "high_confidence_only" and matches:
                        # Only save if any match has confidence > 0.6
                        should_save = any(match['confidence'] > 0.6 for match in matches)
                    elif storage_mode == "no_frames":
                        should_save = False
                    
                    if should_save:
                        frame_path = cctv_system.save_frame(processed_frame, "auto_capture")
                    
                    # Process any matches found
                    for match in matches:
                        if frame_path:
                            cctv_system.log_match(match['name'], match['confidence'], frame_path)
                        
                        current_time = datetime.datetime.now().strftime("%H:%M:%S")
                        recent_match = {
                            'name': match['name'],
                            'confidence': match['confidence'],
                            'time': current_time,
                            'timestamp': datetime.datetime.now().isoformat(),
                            'location': location_name,
                            'latitude': location_lat,
                            'longitude': location_lon
                        }
                        st.session_state.recent_matches.append(recent_match)
                        st.session_state.last_match_time = current_time
                        
                        if len(st.session_state.recent_matches) > 10:
                            st.session_state.recent_matches = st.session_state.recent_matches[-10:]
                    
                    # Update latest frame
                    st.session_state.latest_frame = processed_frame
                    
                    # Perform cleanup if enabled (every 10th iteration to avoid overhead)
                    if enable_cleanup and hasattr(st.session_state, 'monitoring_count'):
                        st.session_state.monitoring_count = getattr(st.session_state, 'monitoring_count', 0) + 1
                        if st.session_state.monitoring_count % 10 == 0:
                            deleted = cctv_system.cleanup_old_frames(cleanup_days)
                            if deleted > 0:
                                st.info(f"🗑️ Cleaned up {deleted} old frames")
                    elif enable_cleanup:
                        st.session_state.monitoring_count = 1
                
                # Rerun to continue monitoring
                st.rerun()
        
        with col1:
            if st.session_state.latest_frame is not None:
                st.image(st.session_state.latest_frame, channels="BGR", use_container_width=True)
            else:
                st.info("No frame captured yet. Click 'Capture Frame' to start.")
    
    with tab2:
        st.header("👥 Known Faces Management")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Upload New Face")
            uploaded_file = st.file_uploader(
                "Choose an image file", 
                type=['png', 'jpg', 'jpeg'],
                help="Upload a clear photo of the person's face"
            )
            
            if uploaded_file is not None:
                # Display uploaded image
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", width=200)
                
                # Get person name
                person_name = st.text_input("Person Name", placeholder="Enter person's name")
                
                if st.button("💾 Save Face") and person_name:
                    # Save image to known_faces directory
                    if not os.path.exists(KNOWN_FACES_DIR):
                        os.makedirs(KNOWN_FACES_DIR)
                    
                    # Save with person name as filename
                    filename = f"{person_name.replace(' ', '_')}.jpg"
                    filepath = os.path.join(KNOWN_FACES_DIR, filename)
                    image.save(filepath)
                    
                    # Reload known faces
                    cctv_system.load_known_faces()
                    
                    st.success(f"✅ Face saved for {person_name}")
                    st.rerun()
        
        with col2:
            st.subheader("Current Known Faces")
            
            if st.session_state.known_face_names:
                for i, name in enumerate(st.session_state.known_face_names):
                    st.write(f"👤 **{name}**")
                    
                    # Try to display the image
                    possible_files = [
                        f"{name}.jpg", f"{name}.jpeg", f"{name}.png",
                        f"{name.replace(' ', '_')}.jpg", f"{name.replace(' ', '_')}.jpeg", f"{name.replace(' ', '_')}.png"
                    ]
                    
                    for filename in possible_files:
                        filepath = os.path.join(KNOWN_FACES_DIR, filename)
                        if os.path.exists(filepath):
                            try:
                                img = Image.open(filepath)
                                st.image(img, width=100)
                                break
                            except:
                                continue
                    
                    st.markdown("---")
            else:
                st.info("No known faces uploaded yet.")
    
    with tab3:
        st.header("📊 Match Logs")
        
        if st.session_state.match_logs:
            # Display recent matches
            st.subheader("Recent Matches")
            
            # Sort by timestamp (most recent first)
            sorted_logs = sorted(st.session_state.match_logs, key=lambda x: x['timestamp'], reverse=True)
            
            for log in sorted_logs[:10]:  # Show last 10 matches
                location_info = log.get('location', {})
                location_name = location_info.get('name', 'Unknown Location')
                
                # Calculate percentage confidence
                confidence_percent = log['confidence'] * 100
                
                with st.expander(f"🚨 {log['name']} at {location_name} - {confidence_percent:.1f}% Match - {log['timestamp'][:19]}"):
                    # Match details section
                    st.markdown(f"### 🎯 Match Details")
                    col_info1, col_info2 = st.columns([1, 1])
                    
                    with col_info1:
                        st.write(f"**👤 Name:** {log['name']}")
                        st.write(f"**🕒 Time:** {log['timestamp'][:19]}")
                        st.write(f"**📍 Location:** {location_name}")
                    
                    with col_info2:
                        # Confidence with color coding
                        if confidence_percent >= 80:
                            st.success(f"**🎯 Confidence:** {confidence_percent:.1f}% (High)")
                        elif confidence_percent >= 60:
                            st.warning(f"**🎯 Confidence:** {confidence_percent:.1f}% (Medium)")
                        else:
                            st.error(f"**🎯 Confidence:** {confidence_percent:.1f}% (Low)")
                        
                        # Display GPS coordinates if available
                        if location_info.get('latitude') and location_info.get('longitude'):
                            lat = location_info['latitude']
                            lon = location_info['longitude']
                            st.write(f"**🌍 GPS:** {lat:.6f}, {lon:.6f}")
                            maps_url = f"https://www.google.com/maps?q={lat},{lon}"
                            st.markdown(f"[🗺️ View on Map]({maps_url})")
                    
                    # Side-by-side image comparison
                    st.markdown(f"### 🖼️ Visual Comparison")
                    
                    col_left, col_right = st.columns([1, 1])
                    
                    with col_left:
                        st.markdown("**📷 Captured Frame**")
                        if 'frame_path' in log and os.path.exists(log['frame_path']):
                            try:
                                captured_img = Image.open(log['frame_path'])
                                st.image(captured_img, caption=f"Live capture at {location_name}", use_container_width=True)
                            except:
                                st.write("❌ Frame image not available")
                        else:
                            st.write("❌ No frame image available")
                    
                    with col_right:
                        st.markdown(f"**👤 Known Face: {log['name']}**")
                        # Try to load the known face image
                        known_img, known_path = cctv_system.get_known_face_image(log['name'])
                        if known_img is not None:
                            try:
                                # Convert BGR to RGB for display
                                known_img_rgb = cv2.cvtColor(known_img, cv2.COLOR_BGR2RGB)
                                known_pil = Image.fromarray(known_img_rgb)
                                st.image(known_pil, caption=f"Reference photo of {log['name']}", use_container_width=True)
                            except:
                                st.write("❌ Known face image not available")
                        else:
                            st.write("❌ Known face image not found")
                    
                    # Match confidence bar
                    st.markdown("### 📈 Match Confidence")
                    progress_color = "normal"
                    if confidence_percent >= 80:
                        progress_color = "normal"  # Green
                    elif confidence_percent >= 60:
                        progress_color = "normal"  # Will show as blue/normal
                    else:
                        progress_color = "normal"  # Will show as blue/normal
                    
                    st.progress(confidence_percent / 100.0)
                    st.write(f"**Match Strength: {confidence_percent:.1f}%**")
                    
                    if confidence_percent >= 80:
                        st.success("✅ High confidence match - Very likely the same person")
                    elif confidence_percent >= 60:
                        st.warning("⚠️ Medium confidence match - Likely the same person")
                    else:
                        st.error("❌ Low confidence match - May not be the same person")
            
            # Statistics
            st.subheader("📈 Statistics")
            
            # Count matches by person
            person_counts = defaultdict(int)
            for log in st.session_state.match_logs:
                person_counts[log['name']] += 1
            
            if person_counts:
                st.bar_chart(dict(person_counts))
        else:
            st.info("No matches logged yet.")
    
    with tab4:
        st.header("🔍 Manual Person Search")
        
        st.subheader("Upload Photo to Search")
        search_file = st.file_uploader(
            "Upload a photo to search for matches", 
            type=['png', 'jpg', 'jpeg'],
            key="search_upload"
        )
        
        if search_file is not None:
            # Display uploaded image
            search_image = Image.open(search_file)
            st.image(search_image, caption="Search Image", width=300)
            
            if st.button("🔍 Search for Matches"):
                # Convert PIL to OpenCV format
                search_cv = cv2.cvtColor(np.array(search_image), cv2.COLOR_RGB2BGR)
                
                # Process the image
                processed_frame, matches = cctv_system.process_frame(
                    search_cv,
                    confidence_threshold=confidence_threshold,
                    show_all_faces=True,  # Always show all faces in search mode
                    detect_reflections=detect_in_reflections,
                    detect_ears=detect_ears,
                    detect_all_angles=detect_all_angles
                )
                
                if matches:
                    st.success(f"Found {len(matches)} match(es):")
                    for match in matches:
                        st.write(f"👤 **{match['name']}** - Confidence: {match['confidence']:.2f}")
                    
                    # Display processed image
                    st.image(processed_frame, channels="BGR", caption="Processed Image with Matches")
                else:
                    st.warning("No known faces found in the uploaded image.")
    
    with tab5:
        st.header("📱 IP Webcam Setup Guide")
        
        st.markdown("""
        ### Setting up IP Webcam on Android:
        
        1. **Download IP Webcam Pro** from Google Play Store
        2. **Open the app** and configure settings:
           - Set video quality (720p recommended)
           - Enable authentication if needed
        3. **Start the server** by tapping "Start Server"
        4. **Note the IP address** shown in the app (e.g., 192.168.1.100:8080)
        5. **Update the URL** in the configuration sidebar
        
        ### URL Format:
        ```
        http://[PHONE_IP]:8080/video
        ```
        
        ### Troubleshooting:
        - Ensure phone and computer are on the same WiFi network
        - Check firewall settings
        - Try accessing the URL in a web browser first
        - For authentication, use: `http://username:password@IP:8080/video`
        
        ### Tips:
        - Position phone at eye level for better face detection
        - Ensure good lighting conditions
        - Keep phone plugged in for continuous operation
        """)
        
        # Test connection
        st.subheader("🔧 Test Connection")
        if st.button("Test IP Webcam Connection"):
            frame, error = cctv_system.capture_from_ip_webcam(webcam_url)
            if frame is not None:
                st.success("✅ Connection successful!")
                st.image(frame, channels="BGR", caption="Test Frame", width=400)
            else:
                st.error(f"❌ Connection failed: {error}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: gray;'>CCTV Face Recognition System - Real-time monitoring with phone camera</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()