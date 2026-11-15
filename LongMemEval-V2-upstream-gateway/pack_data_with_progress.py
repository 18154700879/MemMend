#!/usr/bin/env python3
"""Pack the real dataset behind symlinks, with byte progress; no dependencies.

Put this file in the project root and run: python pack_data_with_progress.py
It can also be renamed to test.py. Edit the constants below for other folders.
Progress counts uncompressed bytes read, not the resulting gzip file size.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
import tempfile
import time


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_ROOT / "data" / "longmemeval-v2"
OUTPUT_FILE = PROJECT_ROOT / "data_full.tar.gz"
ARCHIVE_FOLDER = "data/longmemeval-v2"
COMPRESSION_LEVEL = 6  # gzip: 1 is faster/larger; 9 is slower/smaller.


def size_text(value):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024


def time_text(seconds):
    if seconds is None:
        return "--:--:--"
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class Progress:
    def __init__(self, stream):
        self.stream = stream
        self.tty = bool(getattr(stream, "isatty", lambda: False)())
        self.interval = 0.25 if self.tty else 5.0
        self.last_update = 0.0
        self.started = time.monotonic()
        self.processed = self.files_done = self.total = self.file_count = 0

    def line(self, text, *, force=False, final=False):
        now = time.monotonic()
        if not force and now - self.last_update < self.interval:
            return
        self.last_update = now
        self.stream.write(("\r" if self.tty else "") + text
                          + ("\033[K" if self.tty else "")
                          + ("\n" if final or not self.tty else ""))
        self.stream.flush()

    def scanning(self, count, total, *, force=False, final=False):
        self.line(f"扫描目录：已发现 {count:,} 个文件，原始数据 {size_text(total)}",
                  force=force, final=final)

    def begin(self, total, count):
        self.total, self.file_count = total, count
        self.started = time.monotonic()
        self.render(force=True)

    def render(self, *, force=False, final=False):
        elapsed = time.monotonic() - self.started
        speed = self.processed / elapsed if elapsed > 0 else 0
        fraction = (self.processed / self.total if self.total else
                    self.files_done / self.file_count if self.file_count else 1.0)
        fraction = min(1.0, fraction)
        eta = (self.total - self.processed) / speed if speed else None
        filled = int(24 * fraction)
        bar = "#" * filled + "-" * (24 - filled)
        self.line(f"读取 [{bar}] {fraction:6.2%}  {size_text(self.processed)} / {size_text(self.total)}"
                  f"  {size_text(speed)}/s  文件 {self.files_done:,}/{self.file_count:,}"
                  f"  已用 {time_text(elapsed)}  剩余 {time_text(eta)}",
                  force=force, final=final)

    def advance(self, count):
        self.processed += count
        self.render()


def signature(info):
    # Do not compare atime: reading the file itself can change it.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


@dataclass(frozen=True)
class Entry:
    path: Path
    arcname: str
    metadata: tuple
    is_directory: bool


def scan_source(source, arcname, progress):
    entries, ancestors = [], set()
    total_bytes = file_count = 0

    def visit(path, archive_name):
        nonlocal total_bytes, file_count
        try:
            info = path.stat()  # Follow both file and directory symlinks, like tar -h.
        except OSError as exc:
            raise RuntimeError(f"无法读取文件或软链接目标：{path}") from exc
        directory = stat.S_ISDIR(info.st_mode)
        if not directory and not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"不支持的数据文件类型（仅接受目录和普通文件）：{path}")
        identity = (info.st_dev, info.st_ino)
        if directory and identity in ancestors:
            raise RuntimeError(f"检测到循环软链接，已停止：{path}")
        entries.append(Entry(path, archive_name, signature(info), directory))
        if directory:
            ancestors.add(identity)
            try:
                with os.scandir(path) as listing:
                    names = sorted(item.name for item in listing)
                for name in names:
                    visit(path / name, archive_name + "/" + name)
            finally:
                ancestors.remove(identity)
        else:
            file_count += 1
            total_bytes += info.st_size
        progress.scanning(file_count, total_bytes)

    progress.scanning(0, 0, force=True)
    visit(source, arcname)
    progress.scanning(file_count, total_bytes, force=True, final=True)
    return entries, total_bytes


class ProgressReader:
    def __init__(self, handle, progress):
        self.handle, self.progress = handle, progress

    def read(self, size=-1):
        data = self.handle.read(size)
        self.progress.advance(len(data))
        return data


def pack_directory(source: Path, output: Path, *, arcname="data/longmemeval-v2",
                   compresslevel=6, stream=None):
    """Return archive statistics; a failed run preserves any existing archive."""
    source = Path(source).expanduser().absolute()
    output = Path(output).expanduser().absolute()
    if not source.is_dir():
        raise RuntimeError(f"源目录不存在或软链接目标不可访问：{source}")
    archive_path = PurePosixPath(arcname)
    if (not arcname or archive_path.is_absolute() or ".." in archive_path.parts
            or str(archive_path) in {".", ""}):
        raise ValueError("压缩包内的目录名必须为安全的相对路径")
    if not isinstance(compresslevel, int) or not 0 <= compresslevel <= 9:
        raise ValueError("COMPRESSION_LEVEL 必须在 0 到 9 之间")
    if output.resolve().is_relative_to(source.resolve()):
        raise RuntimeError("压缩包不能放在被打包的目录内")
    progress = Progress(sys.stderr if stream is None else stream)
    started = time.monotonic()
    entries, total = scan_source(source, str(archive_path), progress)
    # A symlink elsewhere in the dataset can also lead back to the output folder.
    resolved_output = output.resolve()
    if any((e.is_directory and resolved_output.is_relative_to(e.path.resolve()))
           or (not e.is_directory and resolved_output == e.path.resolve()) for e in entries):
        raise RuntimeError("压缩包不能位于源目录的软链接目标内")
    output.parent.mkdir(parents=True, exist_ok=True)
    file_count = sum(not e.is_directory for e in entries)
    fd, temporary_name = tempfile.mkstemp(prefix="." + output.name + ".", suffix=".partial", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    progress.begin(total, file_count)
    try:
        with tarfile.open(temporary, "w:gz", dereference=True, compresslevel=compresslevel,
                          copybufsize=1024 * 1024) as archive:
            for entry in entries:
                if signature(entry.path.stat()) != entry.metadata:
                    raise RuntimeError(f"扫描后源文件发生变化，请停止数据写入后重试：{entry.path}")
                if entry.is_directory:
                    archive.addfile(archive.gettarinfo(str(entry.path), arcname=entry.arcname))
                    continue
                with entry.path.open("rb") as handle:
                    if signature(os.fstat(handle.fileno())) != entry.metadata:
                        raise RuntimeError(f"打开时源文件发生变化：{entry.path}")
                    member = archive.gettarinfo(str(entry.path), arcname=entry.arcname, fileobj=handle)
                    archive.addfile(member, ProgressReader(handle, progress))
                    if signature(os.fstat(handle.fileno())) != entry.metadata:
                        raise RuntimeError(f"打包期间源文件发生变化：{entry.path}")
                progress.files_done += 1
                progress.render()
            progress.render(force=True, final=True)
            progress.line("文件已读取完毕，正在完成 gzip 压缩……", force=True, final=True)
        # Also detect ordinary additions/removals and link retargeting while packing.
        for entry in entries:
            if signature(entry.path.stat()) != entry.metadata:
                raise RuntimeError(f"打包期间源目录或文件发生变化：{entry.path}")
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        progress.line("打包未完成，临时文件已清理，已有成品保持原样。", force=True, final=True)
        raise
    result = {"file_count": file_count, "total_bytes": total, "output_bytes": output.stat().st_size,
              "elapsed_seconds": time.monotonic() - started, "output": str(output)}
    progress.line(f"完成：{output}\n文件 {file_count:,} 个，原始 {size_text(total)}，"
                  f"压缩后 {size_text(result['output_bytes'])}，总耗时 {time_text(result['elapsed_seconds'])}",
                  force=True, final=True)
    return result


if __name__ == "__main__":
    try:
        pack_directory(SOURCE_DIR, OUTPUT_FILE, arcname=ARCHIVE_FOLDER, compresslevel=COMPRESSION_LEVEL)
    except KeyboardInterrupt:
        print("已取消。", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as error:
        print(f"打包失败：{error}", file=sys.stderr)
        raise SystemExit(1)
