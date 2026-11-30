# UniPASE — Pinokio launcher

1-click launcher for [UniPASE](https://github.com/xiaobin-rong/unipase) (Xiaobin Rong et al., IEEE TASLP), a universal **speech restoration** model. One model handles:

- background noise and reverberation removal
- clipping and codec artifacts
- packet loss concealment (gaps and dropouts)
- bandwidth extension (narrowband or 16 kHz speech up to 48 kHz)

The upstream project only ships a command-line folder script. This launcher adds a small Gradio web UI (`webui.py`). It lives in the launcher folder, so the cloned `app` repo is not modified.

## How to use

1. **Install**: clones the repo into `app/`, creates the `app/env` virtual environment, installs PyTorch for your GPU, and downloads the four inference checkpoints (about 2.2 GB) from [Hugging Face](https://huggingface.co/Xiaobin-Rong/unipase) into `app/ckpt/`.
2. **Start**: loads the model (on CUDA if available, otherwise on CPU) and opens the web UI.
3. **Single file** tab: upload or record speech, pick an output sample rate, then click **Restore**.
   - *Output sample rate*: "Same as input" by default. At rates above 16 kHz the PostNet adds the missing high frequencies.
   - *Packet loss concealment*: on by default.
   - *Keep stereo*: processes each channel on its own. When off, the input is mixed down to mono.
4. **Batch** tab: drop in several files and download the restored WAVs.

Long recordings are split into overlapping 8-second segments that are cross-faded back together, so files of any length work. Every result is also saved under `outputs/<timestamp>/` as `<name>_unipase.wav`.

The model is trained on **speech**. Music and other non-speech audio will not restore well.

## Notes on the install

- `app/requirements.txt` pins `torch==2.6.0+cu118` and versions that need Python 3.11 or newer. The launcher installs from its own `requirements.txt` with unpinned versions instead, and uses `torch.js` to pick the right PyTorch build (cu128 on NVIDIA, which also covers RTX 50xx cards).
- `espnet` is installed with `--no-deps`, because UniPASE only imports two small base-class modules from it.

## API

The web UI exposes two Gradio endpoints:

- `/enhance`: inputs `(audio, output_sample_rate, plc, keep_stereo)`, output is the restored WAV.
- `/enhance_batch`: inputs `(files, output_sample_rate, plc, keep_stereo)`, output is a list of restored WAVs.

`output_sample_rate` is one of `"Same as input"`, `"16000"`, `"22050"`, `"24000"`, `"32000"`, `"44100"` or `"48000"`. Replace `http://127.0.0.1:7860` below with the URL Pinokio shows for the running app.

### Python

```python
# pip install gradio_client
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860/")
result = client.predict(
    handle_file("noisy.wav"),  # audio
    "48000",                   # output sample rate
    True,                      # packet loss concealment
    False,                     # keep stereo
    api_name="/enhance",
)
print(result)  # local path of the restored WAV
```

### JavaScript

```javascript
// npm install @gradio/client
import { Client, handle_file } from "@gradio/client";
import { readFile } from "node:fs/promises";

const client = await Client.connect("http://127.0.0.1:7860/");
const audio = new Blob([await readFile("noisy.wav")]);
const result = await client.predict("/enhance", [handle_file(audio), "48000", true, false]);
console.log(result.data[0].url);
```

### cURL

```bash
URL=http://127.0.0.1:7860

# 1. upload the file
FILE=$(curl -s -F "files=@noisy.wav" $URL/gradio_api/upload | sed 's/\["\(.*\)"\]/\1/')

# 2. start the job
EVENT_ID=$(curl -s -X POST $URL/gradio_api/call/enhance -H "Content-Type: application/json" \
  -d "{\"data\": [{\"path\": \"$FILE\", \"meta\": {\"_type\": \"gradio.FileData\"}}, \"48000\", true, false]}" \
  | sed 's/.*"event_id":"\([^"]*\)".*/\1/')

# 3. read the result (the "data" line contains the URL of the restored WAV)
curl -s -N $URL/gradio_api/call/enhance/$EVENT_ID
```

### Command line (no UI)

You can also run the upstream folder script with the launcher's environment:

```bash
cd app
env/Scripts/activate        # Windows (macOS/Linux: source env/bin/activate)
python -m inference.inference_long -I <input_dir> -O <output_dir> --download_dir ckpt
```

## Scripts

| Script | What it does |
|---|---|
| `install.js` | Clone the repo, install dependencies and torch, download checkpoints |
| `start.js` | Launch the web UI |
| `update.js` | `git pull` the launcher and the UniPASE repo |
| `reset.js` | Delete `app/` (repo, venv and checkpoints) |

## License

UniPASE is MIT-licensed, with parts adapted from [cisco-open/pase](https://github.com/cisco-open/pase) under Apache-2.0. See `app/LICENSE` and `app/licenses/`.
