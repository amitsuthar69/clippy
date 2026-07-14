## Clippy - AI powered Viral Clip Generator

## 1. Install system dependencies

```bash
sudo pacman -S ffmpeg cmake base-devel git
```

## 2. Build whisper.cpp

```bash
git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build -j --config Release
```

The binary will be at `whisper.cpp/build/bin/whisper-cli`.

## 3. Download the small.en model

```bash
cd whisper.cpp
./models/download-ggml-model.sh small.en
```

This downloads to `whisper.cpp/models/ggml-small.en.bin`.

## 4. Python setup

```bash
cd clippy
python3 -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt
```

## 5. Set environment variables

```bash
export GROQ_API_KEY="your-key-here"
export WHISPER_BIN="/absolute/path/to/whisper.cpp/build/bin/whisper-cli"
export WHISPER_MODELS_DIR="/absolute/path/to/whisper.cpp/models"
export OS_BASE_DIR="/tmp/clippy-data"
```

Note: `WHISPER_MODELS_DIR` should point at the folder containing `ggml-small.en.bin` (whisper.cpp's own models folder from step 3 works fine, or copy the .bin file wherever you like and point this there).

## 6. Run it

```bash
uvicorn webui_server:app --reload  
```