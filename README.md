# IndicDub

IndicDub is a local web app for dubbing single-speaker videos between supported
Indic languages and English. It uses Bodhan or SraVaani for speech recognition,
IndicTrans2 for translation, and Maya 2 Native for voice generation. Review the
original and dub side by side, edit the translated passages, and regenerate your
saved edits together.

## Install on an Apple Silicon Mac

You need macOS 26 or later, Python 3.11, Homebrew, and about 24 GiB for model
downloads. Allow additional space for Python packages and generated videos.

```sh
git clone https://github.com/ayushk1233/IndicDub.git
cd IndicDub
brew install python@3.11 ffmpeg rubberband
python3.11 -m venv .venv
.venv/bin/python -m pip install '.[local-mac]'
.venv/bin/hf download aruntemme/maya2-native-mlx \
  --revision 311f9d51fa6595b81331c1b66dc320a2bce9c400 \
  --include 'maya2_mlx/*' --include pyproject.toml --include README.md --include LICENSE \
  --local-dir models/maya-mlx-code
.venv/bin/python -m pip install ./models/maya-mlx-code
python3.11 -m venv .venv-translation
.venv-translation/bin/python -m pip install '.[indic]'
```

The translation environment uses a separate Transformers version. Keep both
environments in the clone unless you update the paths in the local profile.

## Accept access and download model weights

Sign in to Hugging Face and accept the terms on each gated model page to enable
the full set of language routes.

- [Bodhan Indic speech recognition](https://huggingface.co/bodhan-ai/indic-transcribe-flex)
- [IndicConformer speech recognition fallback](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
- [SraVaani English speech recognition](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0)
- [IndicTrans2 Indic to English](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M)
- [IndicTrans2 English to Indic](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B)

Use a read token from that account, then start the app.

```sh
.venv/bin/hf auth login
.venv/bin/indicdub-review
```

Open **Setup** in [the local app](http://127.0.0.1:8000/setup).

- **Setup commands** provides the Hugging Face sign-in command and all nine
  pinned model download commands. Run the commands you need in Terminal.
- **Local model locations** shows the expected folders, models already in use,
  and model files found elsewhere. Use **Check model locations** after changes.
  The check searches configured model folders, common local model folders and
  the active Hugging Face cache.
- **Check Hugging Face access** verifies read permission for each gated model
  using your local sign-in.

IndicTrans2 downloads use safetensors and skip the duplicate PyTorch binary.
Demucs may download its separation weights on first use.

If you already have model folders, copy `config/local-web.example.json` to
`config/local-web.json`, edit the paths, and restart the app. Relative paths
start at the profile's directory. Put IndicTrans2 models in regular local folders.

You can also check the profile or list the language routes from Terminal.

```sh
.venv/bin/indicdub-review --check-setup
.venv/bin/indicdub languages
```

## Make and review a preview

1. Upload a short, clean clip with one speaker.
2. Choose the dub language. Leave the source on **Detect automatically** or
   select it if detection gets it wrong. Urdu transcription is unavailable.
3. Approve Metal voice generation and choose **Create preview**.
4. Compare the videos, review the transcripts and timing warnings, and correct
   the wording where needed. Save edits for any passages you want to change,
   then choose **Re-dub saved passages** to render them together.
5. Download the reviewed preview from the workspace or **Your dubbed videos**.

To revisit a saved video, choose **Open review** in **Your dubbed videos**.
Compare the original and dub with separate playback controls. Jump to timed
passages or download either transcript when available.

The app keeps uploads, results and reusable source recognition in your local
workspace. Dubbing the same video into a different language can reuse its
verified source transcript. For optional wording suggestions set `GROQ_API_KEY`
in your local environment or an ignored `.env`. A requested suggestion sends
the passage, nearby wording, and timing to Groq.

Use this as a local preview. Review translated wording, voice consistency, and
timing before sharing. A fresh install of the app and its dependencies has been
checked with a synthetic worker. A full first dub from freshly downloaded
weights across the entire pipeline still needs verification.

## Reopen your local library

Start the app with `.venv/bin/indicdub-review` each time. On macOS the default
workspace is `~/Library/Application Support/IndicDub/workspace`. Each Mac user
has their own library.

If you used the previous default `artifacts/review`, start the updated app
from that checkout once to remember it. If you used a custom workspace, save
its path once.

```sh
.venv/bin/indicdub-review --job /path/to/existing/workspace --save-defaults
```

Include `--local-config /path/to/local-config.json` to remember a custom model
profile too. The command saves the paths and exits. Your existing media stays
in its current location. Add `--job` without `--save-defaults` to use another
workspace for just one launch.

## Code layout

- `src/maya_dub/review_ui.py` and the HTML templates handle uploads, model setup,
  preview review, and the dub library.
- `src/maya_dub/local_pipeline.py` connects source preparation and caching, ASR,
  translation, synthesis, timing, audio mastering, and captions.
- `src/maya_dub/segment_redub.py` regenerates edited passages and remixes the
  existing preview.
- `config/` contains the shared defaults and the example local model profile.

Maya 2 Native is maintained by [Maya Research](https://huggingface.co/maya-research/maya2-native).
The app uses the [Maya MLX adapter](https://huggingface.co/aruntemme/maya2-native-mlx).
