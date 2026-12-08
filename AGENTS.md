# Repository guidelines

Read the setup and supported workflow in README.md. The public checkout
contains the local application, its package metadata, and example configuration.

- Keep the FastAPI review UI on loopback. The operator owns model and workspace
  paths. Browser requests must not select executables or model directories.
- Follow the normal pipeline entry points in `src/maya_dub/local_pipeline.py`,
  `src/maya_dub/review_ui.py`, and `src/maya_dub/segment_redub.py`.
- Use a per-user workspace for ordinary launches. Keep legacy files in place
  when remembering an existing workspace. For an interface-only smoke test,
  install `.[review-ui]` with Python 3.11 and run
  `.venv/bin/python -m maya_dub.review_ui` from the checkout.
- Keep shared commands path-free and separate from the local model locations
  and account access checks on Setup. Resolve download destinations from the
  operator's profile in Terminal.
- Keep media operations in FFmpeg and ffprobe. Preserve timestamps relative to
  the original video, saved attempts, and source media.
- Use Python 3.11, four-space indentation, typed persisted contracts, and Ruff
  lint and format checks. Verify the installed CLI outside the checkout with
  `indicdub --help` and `indicdub doctor --json`. Use synthetic media and a fake
  worker for offline web smoke tests.
- Keep model weights, recordings, generated artifacts, local profiles, and
  credentials out of Git. Use the example profile for distributable defaults.
- Obtain explicit operator approval before starting Metal, GPU, or notebook
  inference, sending private files to a service, or using paid compute.
