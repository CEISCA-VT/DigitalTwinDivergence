"""Fetch selected EuRoC files from the official ETH archives using HTTP ranges."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import shutil
import time
import zipfile

import requests

ARCHIVES = {
    "V1": "https://www.research-collection.ethz.ch/server/api/core/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/content",
    "V2": "https://www.research-collection.ethz.ch/server/api/core/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/content",
}
FLIGHTS = ("V1_01_easy", "V1_02_medium", "V1_03_difficult",
           "V2_01_easy", "V2_02_medium", "V2_03_difficult")


class HTTPRangeFile(io.RawIOBase):
    """Seekable, bounded HTTP reader. Reject servers that ignore byte ranges."""

    def __init__(self, url, budget_bytes):
        self.url, self.budget = url, budget_bytes
        self.pos, self.transferred = 0, 0
        self.session = requests.Session()
        self.cache = {}
        response = self._request(0, 0)
        self.size = int(response.headers["Content-Range"].split("/")[-1])
        self.etag = response.headers.get("ETag")

    def _request(self, start, end):
        if self.transferred + end - start + 1 > self.budget:
            raise ValueError("Download budget exhausted; explicitly increase --max-download-gb")
        for attempt in range(6):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"},
                                     timeout=(20, 90), stream=True)
                if r.status_code in (429, 502, 503, 504) and attempt < 5:
                    pause = min(45, 5 * (attempt + 1))
                    r.close()
                    print(f"ETH rate limit/server busy; retrying in {pause}s", flush=True)
                    time.sleep(pause)
                    continue
                if r.status_code != 206:
                    r.close()
                    raise ValueError(f"Expected HTTP 206, received {r.status_code}")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                if not match or tuple(map(int, match.groups()[:2])) != (start, end):
                    r.close()
                    raise ValueError("Incorrect Content-Range")
                r._content = r.content
                if len(r.content) != end - start + 1:
                    raise ValueError("Truncated range response")
                self.transferred += len(r.content)
                return r
            except requests.RequestException:
                if attempt == 5:
                    raise
                time.sleep(attempt + 1)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0:
            raise ValueError("Negative offset")
        return self.pos

    def read(self, size=-1):
        size = min(self.size - self.pos, size if size >= 0 else self.size)
        if size <= 0:
            return b""
        # Cache short ZIP-header reads without fetching neighbouring image data.
        key = (self.pos, size)
        if key not in self.cache:
            data = self._request(self.pos, self.pos + size - 1).content
            if size < 1_000_000:
                self.cache[key] = data
        else:
            data = self.cache[key]
        self.pos += len(data)
        return data

    def close(self):
        if hasattr(self, "session"):
            self.session.close()
        super().close()


class StoredMember(io.RawIOBase):
    """Seek within an uncompressed nested ZIP without downloading the whole file."""

    def __init__(self, source, entry):
        if entry.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Nested ZIP is compressed; selective retrieval is unavailable")
        self.source, self.size, self.pos = source, entry.file_size, 0
        source.seek(entry.header_offset)
        header = source.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid nested ZIP header")
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        self.start = entry.header_offset + 30 + name_len + extra_len

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0:
            raise ValueError("Negative nested offset")
        return self.pos

    def read(self, size=-1):
        size = max(0, min(self.size - self.pos, size if size >= 0 else self.size))
        self.source.seek(self.start + self.pos)
        result = self.source.read(size)
        self.pos += len(result)
        return result


def fetch(root, flight, frames, budget_gb, inspect_only=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with HTTPRangeFile(ARCHIVES[flight[:2]], int(budget_gb * 1e9)) as remote:
        with zipfile.ZipFile(remote) as outer:
            if inspect_only:
                print(json.dumps(dict(archive=remote.url, bytes=remote.size,
                    entries=[dict(name=e.filename, compressed_bytes=e.compress_size,
                                  uncompressed_bytes=e.file_size) for e in outer.infolist()]), indent=2))
                return
            nested = next((e for e in outer.infolist() if e.filename.endswith(f"/{flight}.zip")), None)
            if nested and nested.compress_type != zipfile.ZIP_STORED:
                cache = root / ".download_cache" / f"{flight}.zip"
                cache.parent.mkdir(parents=True, exist_ok=True)
                if not cache.exists():
                    if remote.transferred + nested.compress_size > remote.budget:
                        raise ValueError(f"Official archive nests a compressed ZIP requiring {nested.compress_size / 1e9:.3f} GB; increase budget explicitly")
                    temp = cache.with_suffix(".zip.tmp")
                    print(f"Fetching one nested flight archive ({nested.compress_size / 1e9:.3f} GB)", flush=True)
                    with outer.open(nested) as src, temp.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=32 * 1024 * 1024)
                    temp.replace(cache)
                handle = cache
            else:
                handle = StoredMember(remote, nested) if nested else remote
        with zipfile.ZipFile(handle) as archive:
            entries = archive.infolist()
            if inspect_only:
                print(json.dumps(dict(archive=remote.url, bytes=remote.size,
                    entries=len(entries), sample=[e.filename for e in entries[:30]]), indent=2))
                return
            selected = [e for e in entries if not e.is_dir() and (nested is not None
                        or flight in PurePosixPath(e.filename).parts)]
            if not selected:
                raise ValueError("Flight not present as extracted files; inspect archive layout first")
            images = {cam: sorted([e for e in selected if f"/{cam}/data/" in e.filename
                                   and e.filename.endswith(".png")], key=lambda e: e.filename)
                      for cam in ("cam0", "cam1")}
            keep_images = {e.filename for cam in images.values() for e in (cam if frames is None else cam[:frames])}
            wanted = [e for e in selected if e.filename.endswith((".csv", ".yaml"))
                      or e.filename in keep_images]
            destination = root / flight
            count = 0
            for entry in wanted:
                parts = PurePosixPath(entry.filename).parts
                relative = Path(*parts[parts.index("mav0"):]) if "mav0" in parts else Path(*parts)
                target = destination / relative
                if not target.resolve().is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe ZIP member")
                if target.exists():
                    if target.stat().st_size == entry.file_size:
                        import zlib
                        if zlib.crc32(target.read_bytes()) == entry.CRC:
                            continue
                    raise ValueError(f"Existing file differs: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(entry)
                temp = target.with_suffix(target.suffix + ".tmp")
                temp.write_bytes(data)
                temp.replace(target)
                count += 1
                if count % 100 == 0:
                    print(f"{flight}: {count} files, {remote.transferred / 1e6:.1f} MB transferred", flush=True)
            record = dict(flight=flight, archive_url=remote.url, archive_bytes=remote.size,
                etag=remote.etag, transferred_bytes=remote.transferred, image_frames_per_camera=frames,
                selected_uncompressed_bytes=sum(e.file_size for e in wanted),
                complete_images=frames is None, files_written=count)
            suffix = "full" if frames is None else f"frames{frames}"
            (destination / f"download_{suffix}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(record, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("public_datasets/euroc"))
    p.add_argument("--flights", nargs="+", choices=FLIGHTS, default=["V2_01_easy"])
    p.add_argument("--frames", type=int, default=60, help="0 fetches metadata; omitted default is a 3-s smoke")
    p.add_argument("--full", action="store_true", help="Explicitly download every image in selected flights")
    p.add_argument("--max-download-gb", type=float, default=.3, help="Per-flight transfer budget")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--catalog", type=Path, help="Audit all six flights' archive availability without downloading image archives")
    args = p.parse_args()
    if args.frames < 0 or args.max_download_gb <= 0:
        p.error("frames must be nonnegative and download budget positive")
    if args.catalog:
        records = []
        for room, url in ARCHIVES.items():
            with HTTPRangeFile(url, 10_000_000) as remote:
                with zipfile.ZipFile(remote) as archive:
                    for flight in [f for f in FLIGHTS if f.startswith(room)]:
                        entry = next((e for e in archive.infolist() if e.filename.endswith(f"/{flight}.zip")), None)
                        records.append(dict(flight=flight, available=entry is not None, archive_url=url,
                            etag=remote.etag, member=entry.filename if entry else None,
                            compressed_bytes=entry.compress_size if entry else None,
                            extracted_archive_bytes=entry.file_size if entry else None))
        args.catalog.parent.mkdir(parents=True, exist_ok=True)
        args.catalog.write_text(json.dumps(dict(flights=records), indent=2)+"\n", encoding="utf-8")
        print(json.dumps(records, indent=2))
        return
    for flight in args.flights:
        fetch(args.root, flight, None if args.full else args.frames, args.max_download_gb, args.inspect)


if __name__ == "__main__":
    main()
