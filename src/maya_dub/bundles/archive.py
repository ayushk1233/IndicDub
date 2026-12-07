"""ZIP-only transport with bounded extraction and no links or path aliases."""

import shutil
import stat
import zipfile
from pathlib import Path

from maya_dub.contracts import safe_relative_path


def extract_zip(
    archive: Path,
    destination: Path,
    *,
    max_members: int = 10000,
    max_total_bytes: int = 2 * 1024**3,
    max_file_bytes: int = 512 * 1024**2,
) -> Path:
    """Preflight all members before writing. Destination must not already exist."""
    if min(max_members, max_total_bytes, max_file_bytes) <= 0:
        raise ValueError("archive limits must be positive")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite: {destination}")
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > max_members:
            raise ValueError("archive member count exceeds limit")
        paths = {}
        directory_spellings = {}
        total = 0
        for member in members:
            # ZipInfo normalizes at NUL; orig_filename preserves the supplied name.
            if member.orig_filename != member.filename:
                raise ValueError("archive path contains NUL")
            name = safe_relative_path(member.filename[:-1] if member.is_dir() else member.filename)
            key = name.casefold()
            if key in paths:
                raise ValueError("duplicate/aliased archive paths")
            mode = stat.S_IFMT(member.external_attr >> 16)
            allowed = (0, stat.S_IFDIR) if member.is_dir() else (0, stat.S_IFREG)
            if mode not in allowed or member.flag_bits & 1:
                raise ValueError("archive links/special files/encrypted members are forbidden")
            if member.file_size > max_file_bytes:
                raise ValueError("archive member exceeds size limit")
            if member.is_dir() and member.file_size:
                raise ValueError("archive directory carries data")
            total += member.file_size
            paths[key] = (name, member.is_dir())
            components = name.split("/")
            count = len(components) if member.is_dir() else len(components) - 1
            for end in range(1, count + 1):
                directory = "/".join(components[:end])
                prior = directory_spellings.setdefault(directory.casefold(), directory)
                if prior != directory:
                    raise ValueError("aliased archive directory names")
        if total > max_total_bytes:
            raise ValueError("archive total size exceeds limit")
        for key in paths:
            parts = key.split("/")
            for end in range(1, len(parts)):
                parent = "/".join(parts[:end])
                if parent in paths and not paths[parent][1]:
                    raise ValueError("archive file/directory collision")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir()  # Atomic claim prevents overwriting a concurrent extraction.
        try:
            for member in members:
                name = member.filename[:-1] if member.is_dir() else member.filename
                target = destination / name
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                count = 0
                with bundle.open(member) as source, target.open("xb") as output:
                    while chunk := source.read(1024 * 1024):
                        count += len(chunk)
                        if count > min(member.file_size, max_file_bytes):
                            raise ValueError("archive expanded beyond declared size")
                        output.write(chunk)
                if count != member.file_size:
                    raise ValueError("archive member size mismatch")
        except BaseException:
            shutil.rmtree(destination)
            raise
    return destination
