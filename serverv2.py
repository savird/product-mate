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
import os
import requests
from openai import OpenAI

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# Global state
is_listening = False
audio_queue = queue.Queue()
whisper_model = None
transcript_path = "/Users/savirdillikar/aws-hack/transcript.txt"

# Initialize OpenAI client

# Audio settings for Whisper
SAMPLE_RATE = 16000
CHUNK_SIZE = 1024
RECORD_SECONDS = 3

# BlackHole device name
BLACKHOLE_DEVICE = "BlackHole 2ch"

def initialize_whisper():
    """Load Whisper model (runs once on startup)"""
    global whisper_model
    print("🤖 Loading Whisper model...")
    whisper_model = whisper.load_model("base")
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
        
        if BLACKHOLE_DEVICE.lower() in info['name'].lower() and info['maxInputChannels'] > 0:
            blackhole_index = i
            print(f"    ✅ Found BlackHole device!")
    
    print("="*60)
    p.terminate()
    
    if blackhole_index is None:
        print("\n❌ ERROR: BlackHole not found!")
        print("📦 Install BlackHole 2ch: brew install blackhole-2ch")
    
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
        stream = p.open(
            format=pyaudio.paInt16,
            channels=2,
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
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)
                audio_buffer.append(audio_chunk)
                
                if len(audio_buffer) >= frames_to_record:
                    audio_data = np.concatenate(audio_buffer)
                    audio_buffer = []
                    
                    audio_data = audio_data.astype(np.float32) / 32768.0
                    
                    if len(audio_data) % 2 == 0:
                        audio_data = audio_data.reshape(-1, 2).mean(axis=1)
                    
                    volume = np.abs(audio_data).mean()
                    
                    if volume < 0.01:
                        continue
                    
                    print(f"🎵 Audio detected (volume: {volume:.4f}), transcribing...")
                    
                    with torch.no_grad():
                        result = whisper_model.transcribe(
                            audio_data,
                            language='en',
                            fp16=False
                        )
                    
                    text = result['text'].strip()
                    
                    if text:
                        print(f"📝 Transcribed: {text}")
                        audio_queue.put({"text": text, "timestamp": time.time()})
                        
                        with open(transcript_path, "a", encoding="utf-8") as f:
                            f.write(text + " ")
                        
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

def generate_summary():
    """Read transcript and generate GPT summary"""
    try:
        if not os.path.exists(transcript_path):
            return {"error": "No transcript file found"}
        
        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript = f.read().strip()
        
        if not transcript:
            return {"error": "Transcript is empty"}
        
        print(f"📄 Generating summary for {len(transcript)} characters...")
        
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that creates concise, informative summaries of audio transcripts. Focus on the main topics, key points, and important details."},
                {"role": "user", "content": f"Please provide a comprehensive list of problems that were listed it should be less than 400 characters of the following transcript:\n\n{transcript}"}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        summary = response.choices[0].message.content.strip()
        print(f"✅ Summary generated: {len(summary)} characters")
        
        return {"summary": summary, "transcript_length": len(transcript)}
        
    except Exception as e:
        print(f"❌ Error generating summary: {e}")
        return {"error": str(e)}
@app.route('/post_transcript', methods=['POST'])
def post_transcript_route():
    # Try JSON first
    data = request.get_json(silent=True)
    
    if data and "server_url" in data:
        server_url = data["server_url"]
    else:
        # fallback: maybe plain text in body
        server_url = request.data.decode("utf-8") or "http://127.0.0.1:8000/process-transcript"

    return jsonify(send_transcript_to_server(server_url))


def send_transcript_to_server(server_url: str = "http://localhost:8000/process-transcript") -> dict:
    """Read transcript file and POST to another server."""
    try:
        if not os.path.exists(transcript_path):
            msg = f"Transcript file not found: {transcript_path}"
            print(f"⚠️ {msg}")
            return {"status": "error", "message": msg}

        with open(transcript_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content:
            msg = "Transcript is empty"
            print(f"⚠️ {msg}")
            return {"status": "error", "message": msg}

        payload = {"transcript": content}
        print(f"📤 Sending transcript ({len(content)} chars) to {server_url}...")
        resp = requests.post(server_url, json=payload, timeout=30)

        try:
            resp_json = resp.json()
        except Exception:
            resp_json = {"text": resp.text}

        result = {"status_code": resp.status_code, "response": resp_json}
        print(f"✅ Server responded: {resp.status_code}")
        return {"status": "ok", "result": result}

    except Exception as e:
        print(f"❌ Failed to send transcript: {e}")
        return {"status": "error", "message": str(e)}

@app.route('/start_listening', methods=['POST'])
def start_listening():
    global is_listening
    
    if is_listening:
        return jsonify({"status": "already_listening"})
    
    if not whisper_model:
        return jsonify({"status": "error", "message": "Whisper model not loaded"})
    
    # Clear transcript file
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write("")
    
    # Clear queue
    while not audio_queue.empty():
        audio_queue.get()
    
    is_listening = True
    
    thread = threading.Thread(target=listen_to_system_audio, daemon=True)
    thread.start()
    
    return jsonify({"status": "started", "message": "Listening to system audio..."})

@app.route('/stop_listening', methods=['POST'])
def stop_listening():
    global is_listening
    is_listening = False
    
    print("🛑 Stopping and generating summary...")
    time.sleep(0.5)  # Allow final transcriptions to complete
    
    summary_result = generate_summary()
    
    return jsonify({
        "status": "stopped",
        "message": "Stopped listening",
        "summary": summary_result
    })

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
    print("🚀 Starting System Audio Transcription Server with GPT Summary")
    print("📡 Server will run on http://localhost:5001")
    print("\n⚠️  Make sure to set OPENAI_API_KEY environment variable!")
    print("   export OPENAI_API_KEY='your-key-here'\n")
    
    initialize_whisper()
    
    print("\n✅ Server ready! Play audio and activate the overlay!")
    
    app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)