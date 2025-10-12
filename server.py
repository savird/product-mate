# ==================== server.py (PROPER BlackHole + PyAudio) ====================
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import time
import queue
import numpy as np
import torch
import whisper
import pyaudio
import warnings

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# Global state
is_listening = False
audio_queue = queue.Queue()
whisper_model = None

# Audio settings for Whisper
SAMPLE_RATE = 16000  # Whisper requires 16kHz
CHUNK_SIZE = 1024    # Frames per buffer
RECORD_SECONDS = 3   # Process in 3-second chunks

# BlackHole device name (adjust if using 16ch version)
BLACKHOLE_DEVICE = "BlackHole 2ch"

def initialize_whisper():
    """Load Whisper model (runs once on startup)"""
    global whisper_model
    print("🤖 Loading Whisper model...")
    whisper_model = whisper.load_model("base")  # Change to "tiny", "small", "medium", "large"
    print("✅ Whisper model loaded!")
    
    if torch.cuda.is_available():
        print("🚀 GPU acceleration enabled!")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("🍎 Apple Silicon MPS acceleration enabled!")
    else:
        print("💻 Running on CPU")

def find_blackhole_device():
    """Find BlackHole audio device index"""
    p = pyaudio.PyAudio()
    
    print("\n🎧 Available Audio Devices:")
    print("="*60)
    
    blackhole_index = None
    
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        print(f"[{i}] {info['name']} - Channels: {info['maxInputChannels']}")
        
        # Look for BlackHole device
        if BLACKHOLE_DEVICE.lower() in info['name'].lower() and info['maxInputChannels'] > 0:
            blackhole_index = i
            print(f"    ✅ Found BlackHole device!")
    
    print("="*60)
    p.terminate()
    
    if blackhole_index is None:
        print("\n❌ ERROR: BlackHole not found!")
        print("📦 Install BlackHole 2ch:")
        print("   brew install blackhole-2ch")
        print("\n⚙️  Configure Audio MIDI Setup:")
        print("   1. Open 'Audio MIDI Setup'")
        print("   2. Create Multi-Output Device with:")
        print("      - Your Speakers/Headphones")
        print("      - BlackHole 2ch")
        print("   3. Set Multi-Output as default output")
        print("\n📺 Watch setup guide: https://youtu.be/ZqA97qo4J9c?t=55")
    
    return blackhole_index

def listen_to_system_audio():
    """Capture system audio via BlackHole and transcribe with Whisper"""
    global is_listening
    
    if not whisper_model:
        print("❌ Whisper model not loaded!")
        return
    
    device_index = find_blackhole_device()
    if device_index is None:
        print("❌ Cannot start listening - BlackHole not found")
        return
    
    print(f"🎧 Starting audio capture from BlackHole...")
    
    p = pyaudio.PyAudio()
    
    try:
        # Open audio stream from BlackHole
        stream = p.open(
            format=pyaudio.paInt16,
            channels=2,  # BlackHole 2ch is stereo
            rate=SAMPLE_RATE,
            input=True,
            input_device_index=device_index,
            frames_per_buffer=CHUNK_SIZE
        )
        
        print("✅ Recording from BlackHole")
        print("🎙️  Listening to system audio...")
        
        audio_buffer = []
        frames_to_record = int(SAMPLE_RATE * RECORD_SECONDS / CHUNK_SIZE)
        
        while is_listening:
            try:
                # Read audio chunk
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)
                audio_buffer.append(audio_chunk)
                
                # Process every RECORD_SECONDS of audio
                if len(audio_buffer) >= frames_to_record:
                    # Concatenate buffer
                    audio_data = np.concatenate(audio_buffer)
                    audio_buffer = []
                    
                    # Convert to float32 and normalize
                    audio_data = audio_data.astype(np.float32) / 32768.0
                    
                    # Convert stereo to mono
                    if len(audio_data) % 2 == 0:
                        audio_data = audio_data.reshape(-1, 2).mean(axis=1)
                    
                    # Check for silence
                    volume = np.abs(audio_data).mean()
                    
                    if volume < 0.01:  # Silence threshold
                        print("🤫 Silence detected, skipping...")
                        continue
                    
                    print(f"🎵 Audio detected (volume: {volume:.4f}), transcribing...")
                    
                    # Transcribe with Whisper
                    with torch.no_grad():
                        result = whisper_model.transcribe(
                            audio_data,
                            language='en',  # Change to None for auto-detect
                            fp16=False  # Set True if using CUDA GPU
                        )
                    
                    text = result['text'].strip()
                    
# Inside listen_to_system_audio(), after getting `text`
                if text:
                    print(f"📝 Transcribed: {text}")
                    audio_queue.put({"text": text, "timestamp": time.time()})
                    
                    # Append to transcript.txt
                    with open("/Users/savirdillikar/aws-hack/transcript.txt", "a", encoding="utf-8") as f:
                        f.write(text + "\n")
                else:
                    print("🤷 No speech detected")

                        
            except Exception as e:
                if is_listening:
                    print(f"⚠️  Recording error: {e}")
                    time.sleep(0.5)
        
        stream.stop_stream()
        stream.close()
        
    except Exception as e:
        print(f"❌ Fatal error: {e}")
    finally:
        p.terminate()
    
    print("🛑 Listening stopped")

@app.route('/start_listening', methods=['POST'])
def start_listening():
    global is_listening
    
    if is_listening:
        return jsonify({"status": "already_listening"})
    
    if not whisper_model:
        return jsonify({"status": "error", "message": "Whisper model not loaded"})
    
    is_listening = True
    
    # Start listening in background thread
    thread = threading.Thread(target=listen_to_system_audio, daemon=True)
    thread.start()
    
    return jsonify({"status": "started", "message": "Listening to system audio with Whisper..."})

@app.route('/stop_listening', methods=['POST'])
def stop_listening():
    global is_listening
    is_listening = False
    return jsonify({"status": "stopped", "message": "Stopped listening"})

@app.route('/get_transcription', methods=['GET'])
def get_transcription():
    try:
        text_data = audio_queue.get(timeout=0.03)
        return jsonify({"status": "success", "text": text_data["text"]})
    except queue.Empty:
        return jsonify({"status": "no_data", "text": None})

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        "status": "running",
        "is_listening": is_listening,
        "queue_size": audio_queue.qsize(),
        "whisper_loaded": whisper_model is not None
    })

if __name__ == '__main__':
    print("🚀 Starting System Audio Transcription Server")
    print("📡 Server will run on http://localhost:5001")
    print("\n" + "="*60)
    print("⚠️  REQUIRES: BlackHole 2ch virtual audio device")
    print("="*60)
    print("\n📦 Setup Instructions:")
    print("   1. Install BlackHole:")
    print("      brew install blackhole-2ch")
    print("\n   2. Configure Audio MIDI Setup:")
    print("      - Open 'Audio MIDI Setup' app")
    print("      - Click '+' > 'Create Multi-Output Device'")
    print("      - Check both: Your Speakers + BlackHole 2ch")
    print("      - Right-click > 'Use This Device For Sound Output'")
    print("\n   3. Set Multi-Output as default in System Preferences")
    print("\n📺 Video guide: https://youtu.be/ZqA97qo4J9c?t=55")
    print("\n" + "="*60 + "\n")
    
    # Initialize Whisper model
    initialize_whisper()
    
    print("\n✅ Server ready! Play audio and activate the overlay!")
    
    app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)


# ==================== requirements.txt ====================
"""
Flask==3.0.0
flask-cors==4.0.0
openai-whisper==20231117
PyAudio==0.2.14
numpy==1.24.3
torch>=2.0.0
"""
