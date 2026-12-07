"""Persistent cache for local source preparation, language detection and recognition."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from importlib import metadata
from pathlib import Path
from typing import Any


def file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _source_entry(output: Path, video_hash: str, name: str) -> Path:
    root = output.parent / ".source-cache"
    parent = root / video_hash
    entry = parent / name
    if any(path.is_symlink() for path in (root, parent, entry)):
        raise ValueError("source cache location is a symlink")
    return entry


def _deleted(output: Path, video_hash: str) -> Path:
    return output.parent / ".source-cache" / ".deleted" / video_hash


def _created_after_deletion(entry: Path, output: Path, video_hash: str) -> bool:
    """Allow fresh preparation after re-upload while historical ASR stays blocked."""
    try:
        deleted_at = _deleted(output, video_hash).stat().st_mtime_ns
    except FileNotFoundError:
        return True
    return entry.stat().st_mtime_ns > deleted_at


def _key(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def language_cache_identity(options: Any, config: Any, video_hash: str) -> str:
    """Key automatic detection to the detector model, code and decoding runtime."""
    from maya_dub.asr_worker import model_tree_digest
    from maya_dub.speech_activity import _ffmpeg_version

    return _key(
        {
            "video": video_hash,
            "revision": options.asr_revision,
            "model": model_tree_digest(options.asr_model),
            "code": file_hash(Path(__file__).with_name("asr_worker.py")),
            "ffmpeg": _ffmpeg_version(config.ffmpeg, config.tool_timeout_seconds),
            "torch": metadata.version("torch"),
            "transformers": metadata.version("transformers"),
        }
    )


def load_cached_language(output: Path, video_hash: str, key: str) -> dict[str, Any] | None:
    from maya_dub.asr_worker import choose_language

    try:
        path = _source_entry(output, video_hash, f"language-{key}.json")
        if not _created_after_deletion(path, output, video_hash):
            return None
        content = json.loads(path.read_text(encoding="utf-8"))
        evidence = content["evidence"]
        if (
            content["key"] == key
            and content["video_sha256"] == video_hash
            and content["evidence_sha256"] == _key(evidence)
            and evidence["review_required"] is True
            and evidence["language"] == choose_language(evidence["probes"])
        ):
            return evidence
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return None


def store_cached_language(
    output: Path, video_hash: str, key: str, evidence: dict[str, Any]
) -> None:
    """Publish a completed result atomically so interrupted runs cannot seed reuse."""
    path = _source_entry(output, video_hash, f"language-{key}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(
                {
                    "key": key,
                    "video_sha256": video_hash,
                    "evidence": evidence,
                    "evidence_sha256": _key(evidence),
                },
                stream,
            )
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def prepared_cache_identity(options: Any, config: Any, video_hash: str) -> str:
    """Separate media preparation identity from ASR and translation model revisions."""
    from maya_dub.speech_activity import _ffmpeg_version

    source_root = Path(__file__).parent
    return _key(
        {
            "policy": "full-excerpt-single-speaker-v1",
            "video": video_hash,
            "language": options.source_language,
            "ffmpeg": _ffmpeg_version(config.ffmpeg, config.tool_timeout_seconds),
            "ffprobe": _ffmpeg_version(config.ffprobe, config.tool_timeout_seconds),
            "code": {
                name: file_hash(source_root / name) for name in ("media.py", "speech_activity.py")
            },
        }
    )


def restore_prepared_source(ctx: Any, video_hash: str, key: str) -> bool:
    """Restore verified ingest and VAD input without converting the media again."""
    from maya_dub.bundles.io import describe_audio, describe_file, read_record
    from maya_dub.contracts import digest
    from maya_dub.speech_activity import DerivedVadAudio
    from maya_dub.transcription import _verified_ingest

    destination = ctx.options.output / "derived-audio"
    if destination.exists() or destination.is_symlink():
        return False
    copied = False
    try:
        cache = _source_entry(ctx.options.output, video_hash, f"prepared-{key}")
        manifest_path = cache / "manifest.json"
        if not _created_after_deletion(manifest_path, ctx.options.output, video_hash):
            return False
        derived_path = cache / "derived-vad-audio.json"
        if any(path.is_symlink() for path in (manifest_path, derived_path, cache / "vad.wav")):
            return False
        manifest = json.loads(manifest_path.read_text())
        if (manifest["key"], manifest["video_sha256"]) != (key, video_hash):
            return False
        job = Path(manifest["job"])
        if job.is_symlink() or not job.resolve().is_relative_to(ctx.config.artifacts_dir.resolve()):
            return False
        source, ingest = _verified_ingest(job)
        derived = read_record(derived_path, DerivedVadAudio)
        if (
            source.source_sha256 != video_hash
            or source.source_language != ctx.options.source_language
            or derived.job_id != source.job_id
            or derived.source_sha256 != video_hash
            or derived.source_digest != digest(source)
            or derived.ingest_digest != digest(ingest)
            or derived.excerpt_audio != ingest.excerpt_audio
            or derived.original_start_seconds != source.excerpt.start_seconds
            or describe_file(job, ingest.preview.path) != ingest.preview
            or derived.output.path != "vad.wav"
            or digest(derived) != manifest["derived_digest"]
            or describe_audio(cache, "vad.wav") != derived.output
        ):
            return False
        destination.mkdir()
        copied = True
        for path in (derived_path, cache / "vad.wav"):
            shutil.copy2(path, destination / path.name)
        if (
            read_record(destination / derived_path.name, DerivedVadAudio) != derived
            or describe_audio(destination, "vad.wav") != derived.output
        ):
            raise ValueError("prepared source changed while copying")
        ctx.data.update(job=job, ingest=ingest, derived_root=destination, derived=derived)
        ctx.warnings.append("Verified saved source preparation reused.")
        return True
    except (OSError, ValueError, KeyError, TypeError):
        if copied:
            shutil.rmtree(destination)
        return False


def store_prepared_source(
    ctx: Any, video_hash: str, key: str, *, replace_existing: bool = False
) -> None:
    from maya_dub.contracts import digest

    target = _source_entry(ctx.options.output, video_hash, f"prepared-{key}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not replace_existing:
            return
        target.rename(target.parent / f".invalid-prepared-{uuid.uuid4().hex}")
    with tempfile.TemporaryDirectory(prefix=".pending-prepared-", dir=target.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        for name in ("derived-vad-audio.json", "vad.wav"):
            shutil.copy2(ctx.data["derived_root"] / name, staging / name)
        (staging / "manifest.json").write_text(
            json.dumps(
                {
                    "video_sha256": video_hash,
                    "key": key,
                    "job": str(ctx.data["job"].resolve()),
                    "derived_digest": digest(ctx.data["derived"]),
                }
            ),
            encoding="utf-8",
        )
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir() or target.is_symlink():
                raise


def cache_identity(options: Any, config: Any, *, video_hash: str | None = None) -> tuple[str, str]:
    from maya_dub.asr_worker import model_tree_digest
    from maya_dub.speech_activity import _ffmpeg_version

    if video_hash is None:
        video_hash = file_hash(options.video)
    source_root = Path(__file__).parent
    modules = (
        "source_cache.py",
        "local_pipeline.py",
        "media.py",
        "speech_activity.py",
        "asr_worker.py",
        "transcription.py",
        "draft_workflow.py",
    )
    versions = {}
    for package in ("silero-vad", "torch", "torchaudio", "transformers", "onnxruntime"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    identity = {
        "schema": 1,
        "video_sha256": video_hash,
        "language": options.source_language,
        "primary_revision": options.asr_revision,
        "fallback_revision": options.asr_fallback_revision,
        "primary_sha256": model_tree_digest(options.asr_model),
        "fallback_sha256": model_tree_digest(options.asr_fallback),
        "prosody_merge": options.prosody_merge,
        "ffmpeg": _ffmpeg_version(config.ffmpeg, config.tool_timeout_seconds),
        "versions": versions,
        "code": {name: file_hash(source_root / name) for name in modules},
    }
    key = _key(identity)
    return video_hash, key


def restore_source_cache(ctx: Any, video_hash: str, key: str) -> bool:
    from maya_dub.bundles.io import describe_audio, describe_file, read_record
    from maya_dub.contracts import TranscriptRecord, digest
    from maya_dub.draft_workflow import DraftSegmentation
    from maya_dub.speech_activity import DerivedVadAudio, load_local_speech_activity
    from maya_dub.transcription import ASRDraft, _verified_ingest

    root = ctx.options.output.parent / ".source-cache"
    video_dir = root / video_hash
    cache = video_dir / key
    if (
        root.is_symlink()
        or video_dir.is_symlink()
        or cache.is_symlink()
        or not cache.is_dir()
        or _deleted(ctx.options.output, video_hash).exists()
    ):
        return False
    try:
        manifest = json.loads((cache / "manifest.json").read_text())
        if manifest["key"] != key or manifest["video_sha256"] != video_hash:
            return False
        required = {
            "asr/asr.json",
            "asr/receipt.json",
            "derived-audio/derived-vad-audio.json",
            "derived-audio/vad.wav",
            "vad.json",
            "asr-windows.json",
            "segmentation.json",
            "transcript.json",
        }
        if not required.issubset(manifest["files"]):
            return False
        for name, expected in manifest["files"].items():
            path = cache / name
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(cache.resolve())
            ):
                return False
            if file_hash(path) != expected:
                return False
        job = Path(manifest["job"])
        if job.is_symlink() or not job.resolve().is_relative_to(ctx.config.artifacts_dir.resolve()):
            return False
        source, ingest = _verified_ingest(job)
        if (
            source.source_sha256 != video_hash
            or source.source_language != ctx.options.source_language
            or file_hash(ctx.options.video) != video_hash
            or describe_file(job, ingest.preview.path) != ingest.preview
        ):
            return False
        draft = read_record(cache / "asr/asr.json", ASRDraft)
        segmentation = read_record(cache / "segmentation.json", DraftSegmentation)
        derived = read_record(cache / "derived-audio/derived-vad-audio.json", DerivedVadAudio)
        if (
            draft.job_id != source.job_id
            or derived.job_id != source.job_id
            or draft.source_sha256 != video_hash
            or draft.audio != ingest.excerpt_audio
            or draft.source_interval != source.excerpt
            or segmentation.asr_digest != digest(draft)
            or derived.ingest_digest != digest(ingest)
            or describe_audio(cache / "derived-audio", derived.output.path) != derived.output
        ):
            return False
        activity = load_local_speech_activity(cache)
        transcript = read_record(cache / "transcript.json", TranscriptRecord)
        receipt = json.loads((cache / "asr/receipt.json").read_text())
        if (
            transcript != segmentation.transcript
            or receipt.get("status") != "unreviewed"
            or receipt.get("asr_digest") != digest(draft)
            or activity.audio_sha256 != derived.output.sha256
            or activity.sample_rate != derived.output.sample_rate
            or activity.sample_count != derived.output.sample_count
        ):
            return False
        for name in ("derived-audio", "asr"):
            shutil.copytree(cache / name, ctx.options.output / name)
        for name in (
            "vad.json",
            "asr-windows.json",
            "segmentation.json",
            "transcript.json",
            "prosody-join.json",
        ):
            if (cache / name).is_file():
                shutil.copy2(cache / name, ctx.options.output / name)
        for name, expected in manifest["files"].items():
            if file_hash(ctx.options.output / name) != expected:
                raise ValueError("cached source evidence changed while copying")
        ctx.data.update(
            job=job,
            ingest=ingest,
            derived_root=ctx.options.output / "derived-audio",
            derived=derived,
            asr=draft,
            segmentation=segmentation,
            activity=activity,
            source_cache_hit=True,
        )
        ctx.warnings.append("Verified saved source transcript reused; ASR remains unreviewed.")
        return True
    except (OSError, ValueError, KeyError, TypeError):
        for name in ("derived-audio", "asr"):
            path = ctx.options.output / name
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
        for name in (
            "vad.json",
            "asr-windows.json",
            "segmentation.json",
            "transcript.json",
            "prosody-join.json",
        ):
            (ctx.options.output / name).unlink(missing_ok=True)
        return False


def store_source_cache(ctx: Any, video_hash: str, key: str) -> None:
    root = ctx.options.output.parent / ".source-cache"
    parent = root / video_hash
    if root.is_symlink() or parent.is_symlink():
        raise ValueError("source cache location is a symlink")
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / key
    if target.exists():
        (root / ".deleted" / video_hash).unlink(missing_ok=True)
        return
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=parent))
    try:
        for name in ("derived-audio", "asr"):
            shutil.copytree(ctx.options.output / name, temporary / name)
        for name in (
            "vad.json",
            "asr-windows.json",
            "segmentation.json",
            "transcript.json",
            "prosody-join.json",
        ):
            source = ctx.options.output / name
            if source.is_file():
                shutil.copy2(source, temporary / name)
        files = {
            p.relative_to(temporary).as_posix(): file_hash(p)
            for p in temporary.rglob("*")
            if p.is_file()
        }
        (temporary / "manifest.json").write_text(
            json.dumps(
                {
                    "key": key,
                    "video_sha256": video_hash,
                    "job": str(ctx.data["job"].resolve()),
                    "files": files,
                },
                indent=2,
            )
            + "\n"
        )
        try:
            os.rename(temporary, target)
        except OSError:
            if not target.is_dir() or target.is_symlink():
                raise
        (root / ".deleted" / video_hash).unlink(missing_ok=True)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def quarantine_invalid_cache(ctx: Any, video_hash: str, key: str) -> None:
    """Keep invalid evidence aside so a successful new ASR can repopulate the cache."""
    target = ctx.options.output.parent / ".source-cache" / video_hash / key
    if target.parent.parent.is_symlink() or target.parent.is_symlink() or target.is_symlink():
        raise ValueError("source cache entry is a symlink")
    if target.is_dir():
        try:
            target.rename(target.parent / f".invalid-{uuid.uuid4().hex}")
        except FileNotFoundError:
            pass


def seed_from_previous_attempt(ctx: Any, video_hash: str, key: str) -> bool:
    """Import an earlier ASR only when its source, models and saved evidence match."""
    from types import SimpleNamespace

    from maya_dub.asr_worker import PRIMARY_MODEL_IDS, model_tree_digest
    from maya_dub.bundles.io import read_record
    from maya_dub.contracts import digest
    from maya_dub.draft_workflow import (
        DraftSegmentation,
        merge_continuation_segments,
        segment_asr_draft,
    )
    from maya_dub.speech_activity import DerivedVadAudio, _ffmpeg_version
    from maya_dub.transcription import ASRDraft, _verified_ingest

    if (ctx.options.output.parent / ".source-cache" / ".deleted" / video_hash).exists():
        return False
    primary_hash = model_tree_digest(ctx.options.asr_model)
    fallback_hash = model_tree_digest(ctx.options.asr_fallback)
    ffmpeg_version = _ffmpeg_version(ctx.config.ffmpeg, ctx.config.tool_timeout_seconds)
    for attempt in ctx.options.output.parent.glob("attempt-*"):
        if attempt == ctx.options.output or attempt.is_symlink() or not attempt.is_dir():
            continue
        try:
            status = json.loads((attempt / "status.json").read_text())
            job = Path(status["job"])
            if job.is_symlink() or not job.resolve().is_relative_to(
                ctx.config.artifacts_dir.resolve()
            ):
                continue
            source, ingest = _verified_ingest(job)
            if (
                source.source_sha256 != video_hash
                or source.source_language != ctx.options.source_language
            ):
                continue
            draft = read_record(attempt / "asr/asr.json", ASRDraft)
            segmentation = read_record(attempt / "segmentation.json", DraftSegmentation)
            derived = read_record(attempt / "derived-audio/derived-vad-audio.json", DerivedVadAudio)
            receipt = json.loads((attempt / "asr/receipt.json").read_text())
            settings = draft.provenance.settings
            if (
                receipt.get("status") != "unreviewed"
                or receipt.get("asr_digest") != digest(draft)
                or receipt.get("provenance") != draft.provenance.model_dump(mode="json")
                or receipt.get("windows_sha256") != file_hash(attempt / "asr-windows.json")
                or draft.source_sha256 != video_hash
                or draft.job_id != source.job_id
                or draft.audio != ingest.excerpt_audio
                or draft.source_interval != source.excerpt
                or draft.provenance.language != source.source_language
                or draft.provenance.model_id
                != PRIMARY_MODEL_IDS["sravaani" if source.source_language == "en" else "bodhan"]
                or draft.provenance.model_revision != ctx.options.asr_revision
                or draft.provenance.model_files_sha256 != primary_hash
                or draft.provenance.engine_version != metadata.version("transformers")
                or settings.get("primary_engine")
                != ("sravaani" if source.source_language == "en" else "bodhan")
                or settings.get("device") != "cpu"
                or settings.get("timestamp_granularity") != "window"
                or settings.get("fallback_revision") != ctx.options.asr_fallback_revision
                or settings.get("fallback_sha256") != fallback_hash
                or settings.get("asr_audio_sha256") != derived.output.sha256
                or derived.source_sha256 != video_hash
                or derived.ingest_digest != digest(ingest)
                or derived.source_digest != digest(source)
                or derived.excerpt_audio != ingest.excerpt_audio
                or derived.ffmpeg_version != ffmpeg_version
            ):
                continue
            observations = receipt.get("windows", [])
            if len(observations) != len(draft.chunks) or any(
                row.get("selected") not in ("primary", "fallback")
                or chunk.text != row.get(f"{row.get('selected')}_text")
                or row.get(f"{row.get('selected')}_flags") != []
                or abs(
                    chunk.start_seconds
                    - (source.excerpt.start_seconds + row["interval"]["start_seconds"])
                )
                > 1 / 16000
                or abs(
                    chunk.end_seconds
                    - (source.excerpt.start_seconds + row["interval"]["end_seconds"])
                )
                > 1 / 16000
                for row, chunk in zip(observations, draft.chunks, strict=True)
            ):
                continue
            expected = segment_asr_draft(draft)
            if ctx.options.prosody_merge:
                expected, _ = merge_continuation_segments(expected)
            if expected != segmentation:
                continue
            old_ctx = SimpleNamespace(options=SimpleNamespace(output=attempt), data={"job": job})
            store_source_cache(old_ctx, video_hash, key)
            if restore_source_cache(ctx, video_hash, key):
                ctx.warnings.append("Source transcript imported from a verified earlier attempt.")
                return True
            quarantine_invalid_cache(ctx, video_hash, key)
        except (OSError, ValueError, KeyError, TypeError, metadata.PackageNotFoundError):
            continue
    return False
