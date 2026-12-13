# Wall-E Vision, Local VLM & Animatronic Prototype (ROCO507)

Compressed **2-script architecture**:
- **`walle_brain.py`** — Single PC script running on your RTX 5080 laptop:
  - Dual 30 FPS MJPG webcam threads + **YuNet neural face / MOG2 motion / stereo proximity tracker**
  - Async **local Ollama VLM** (`qwen2.5vl:7b` / `qwen2.5vl:3b` / `gemma3:4b`) with live model hot-swap, session object memory, and CSV logging
  - **Real-time Wall-E Voice & Soundboard**: instant offline SAPI5 + Ben-Burtt chest-speaker FX (`~110 ms`) or optional Voicebox TTS, 9 procedural `.wav` sound clips (`eva_call.wav`, `ta_da.wav`, etc.), and 50 Hz live FFT audio envelope
  - **50 Hz One-Sided Servo Animator** with speech-synced brow micro-bounce, thinking/listening poses, optional USB Serial (`COM3`) streaming, and `servo_calibration.json` persistence
  - **BnL Retro-Futuristic Web Control Deck** (`http://127.0.0.1:8765`) with dual MJPEG eye feeds, animated SVG Wall-E binocular head, 8-band/16-band audio visualizers, Push-to-Talk & Hands-Free Auto-VAD microphone with echo guard, direct text chat, and live Servo Calibration Studio
- **`walle_esp32.ino`** — Single ESP32 + PCA9685 (`0x40`) Arduino sketch receiving 50 Hz `L,R,BL,BR` angle packets over USB Serial (`zero_servos.ino` included for initial bench zeroing/range verification).

---

## Quick Setup (Windows)

1. **Install Python 3.11 or 3.12** from https://www.python.org/downloads/windows/ (tick **Add python.exe to PATH**).
2. **Install Ollama** from https://ollama.com/download/windows, then pull the local VLM:
   ```powershell
   ollama pull qwen2.5vl:7b
   ```
   *(Optional faster model: `ollama pull qwen2.5vl:3b`)*
3. **Create `.venv` and install packages** inside `d:\UNI-POST-GRAD\ROCO507\walle_robot`:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

---

## Running

1. **Find your two Microsoft LifeCam Cinema indices** (plug them into separate USB root ports):
   ```powershell
   .\.venv\Scripts\python.exe walle_brain.py --list-cams
   ```
2. **Launch Wall-E** (automatically picks the two external webcams if 3+ cameras are detected; both eyes display live at 30 FPS while the VLM inspects a crisp primary-eye frame by default to avoid duplicate counting):
   ```powershell
   .\.venv\Scripts\python.exe walle_brain.py
   ```
   To specify camera indices manually:
   ```powershell
   .\.venv\Scripts\python.exe walle_brain.py --left-cam 0 --right-cam 1
   ```
   Or test without cameras plugged in:
   ```powershell
   .\.venv\Scripts\python.exe walle_brain.py --simulate-cams
   ```
3. **Later, when ESP32 is connected over USB** (uncomment `pyserial` in `requirements.txt` first):
   ```powershell
   .\.venv\Scripts\python.exe walle_brain.py --port COM4
   ```

### Useful Flags & Shortcuts
- **Flags:** `--model qwen2.5vl:3b` (or `gemma3:4b`), `--stereo-vlm`, `--web-port 8765`, `--no-browser`, `--legacy-ui` (classic OpenCV window), `--voicebox-tts`, `--no-voicebox`, `--no-walle-fx`, `--no-tts`, `--no-auto`
- **Web UI Controls:** Dual live eye feeds, **Hands-Free VAD** / **Talk `[V]`**, direct **Text Chat**, live **Ollama model hot-swap**, **ESP32 COM port modal**, and **Servo Calibration Studio** (with one-click C++ `channels[4]` snippet copy)
- **Keyboard Shortcuts:** `Space` (scan now), `V` (Push-to-Talk to Wall-E), `A` (toggle Auto-VLM), `S` (swap Left/Right eyes), `T` (toggle TTS), `F` (toggle Wall-E voice FX), `M` (mute), `1–7` (test emotions)
- **Custom sounds:** drop `.wav` files into `sounds/` (`ooh.wav`, `whoa.wav`, `happy_chirp.wav`, `sad_whir.wav`, `curious_beep.wav`, `confused_trill.wav`, `startup_chime.wav`, `eva_call.wav`, `ta_da.wav`) — existing files are never overwritten.
