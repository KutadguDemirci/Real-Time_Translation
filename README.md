# Local Real-Time Translation

Speak into a microphone and hear the translation in your chosen language. The desktop app runs speech recognition, translation, and voice synthesis locally. Live translation runs on Apple Silicon Macs.

## Quick start on Mac

Use **Python 3.11 with Tkinter**. Run this once from the repository root to install the app and download the models.

```bash
python3.11 -m venv .venv &&
source .venv/bin/activate &&
python -m pip install -e '.[audio,inference,translation,tts,qwen-asr]' &&
python models/install_qwen_tts_mlx_runtime.py &&
python models/fetch_models.py &&
python models/fetch_translation_models.py &&
python models/fetch_qwen_asr.py &&
python models/fetch_qwen_tts_mlx.py
```

Start the app from the repository root.

```bash
REAL_TIME_TRANSLATION_MODEL_DIR="$PWD/models/local" .venv/bin/local-translator
```

Allow microphone access when macOS asks. The first setup downloads several models, including a roughly 2 GB TTS checkpoint. Subsequent sessions can run offline.

## Live translation

![Live English-to-Mandarin translation showing the original phrases and translated messages](docs/screenshots/local-translator.png)

1. In **Configuration**, choose the spoken and output languages, microphone, and speakers.
2. Choose **Qwen3-ASR** for any supported input language or **Sherpa-ONNX** for English and French.
3. Click **Start listening**. Speak, then pause to let the app translate and play the phrase.

Input supports English, French, Turkish, German, Spanish, Italian, and Mandarin Chinese. Speech output supports all of those languages except Turkish.

The app commits a phrase after a pause. You can adjust this with **End of speech wait**, which defaults to 800 ms. Once translation is ready, Qwen3-TTS streams the audio so playback can begin while the rest of the phrase is being generated. Open a translated message to compare **TTS first chunk** with **TTS total**.

### Configuration

![Expanded Configuration panel showing the English input, Mandarin output, Qwen3-ASR, and audio controls](docs/screenshots/configuration.png)

With **Qwen3-ASR**, use **Vocabulary / context** to give recognition a hint about names or specialist terms.

## Voice Studio

![Voice Studio with voice selection, recording, and audition controls](docs/screenshots/voice-studio.png)

Choose **Agent** or **Cartoon** to use a preset, or record or import a WAV, name it, and save it as a voice profile. You can leave the transcript blank. Select your profile, confirm permission to use the voice, and click **Generate sample** to hear your audition text in the selected speech language. The selected voice also applies to live translation.

**Speech variation** controls how much the delivery can vary, on a scale from 0.1 to 1.0. The app plays Voice Studio samples after generation finishes.

## Speaker-only voice conditioning

Qwen3-TTS extracts a fixed-size speaker embedding from the reference audio and caches it locally. It profiles longer recordings in chunks, then reuses the resulting embedding for each sample and live phrase. Model startup verifies the downloaded assets against the local manifest. Saved voice recordings and embeddings are stored on the device.

## Development

Run the test suite with `.venv/bin/python -m unittest discover -s tests -v`. See the [architecture](docs/architecture.md), [platform notes](docs/platform_support.md), [model setup](models/README.md), and [model licences](docs/model_licenses.md) for more detail.

On macOS, settings are stored in `~/Library/Application Support/LocalRealTimeTranslation/settings.yaml`. Use `REAL_TIME_TRANSLATION_CONFIG_DIR` or `REAL_TIME_TRANSLATION_SETTINGS_FILE` to override that location.
