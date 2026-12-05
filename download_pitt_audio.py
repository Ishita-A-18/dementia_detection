"""
Download the Pitt Cookie Theft recordings from the DementiaBank media server.

Fetches exactly the recordings that match the transcripts in
datasets/Pitt/{Dementia,Control}/cookie/ (552 files), into

    pitt_audio/Dementia/cookie/<id>.wav
    pitt_audio/Control/cookie/<id>.wav

which is the layout multimodal_fusion.py --audio_dir pitt_audio expects.
When a recording exists as both .wav and .mp3, the .wav (the noise-removed
original) is taken. Every file is checked after download (it must open as
audio and be at least as long as its transcript's time-stamps); files that
fail the check are deleted and retried on the next run, and valid files are
skipped, so the script can simply be re-run.

The media server streams audio the way a browser's audio player requests it
(HTTP range requests), so files are fetched piece by piece until complete.

You need a DementiaBank membership. The media server uses the TalkBank
browser login (no password prompt), so the script reuses your browser's
login session:

  1. Log in and open https://media.talkbank.org/dementia/English/Pitt/Dementia/cookie/
     in your browser (you should see the list of audio files).
  2. Press F12 -> Network tab -> refresh the page -> click the first request
     ("cookie/") -> Headers -> Request Headers -> copy the value of "Cookie".
  3. In your own terminal, first test one file:

         python download_pitt_audio.py --cookie "PASTE-THE-COOKIE-VALUE" --debug

     and if that reports a complete, valid file, download everything:

         python download_pitt_audio.py --cookie "PASTE-THE-COOKIE-VALUE"

The cookie is your login: don't share it or paste it anywhere else. This
script does not save or print it.

Data use: these recordings fall under the DementiaBank data use agreement.
pitt_audio/ is git-ignored; do not commit or share it.
"""

import argparse
import re
import struct
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests

BASE = "https://media.talkbank.org/dementia/English/Pitt/"
GROUPS = ("Dementia", "Control")
PREFERENCE = (".wav", ".mp3")          # first match wins
MIN_BYTES = 20_000                     # anything smaller is not a real recording


class LoginError(RuntimeError):
    pass


def expected_ids(datasets_dir):
    """{group: {stem: last time-stamp in seconds}} from the transcripts."""
    ids = {}
    for g in GROUPS:
        d = Path(datasets_dir) / "Pitt" / g / "cookie"
        ids[g] = {}
        for p in sorted(d.glob("*.cha")):
            stamps = [int(m) for m in re.findall(r"\d+_(\d+)", p.read_text(encoding="utf-8", errors="ignore"))]
            ids[g][p.stem] = max(stamps) / 1000 if stamps else 0.0
        if not ids[g]:
            sys.exit(f"No transcripts found in {d}; check --datasets_dir")
    return ids


def check_login(r):
    is_html = r.headers.get("Content-Type", "").startswith("text/html")
    if is_html and "initAuthModals" in r.text[:2000]:
        raise LoginError("the server returned its login page: the cookie is missing, wrong or expired")
    if r.status_code in (401, 403):
        raise LoginError(f"HTTP {r.status_code}: access refused (cookie expired, or no media access)")


def list_folder(session, url):
    """Return {stem: (filename, absolute_url)} for the audio files in a listing."""
    r = session.get(url, timeout=60)
    check_login(r)
    r.raise_for_status()
    found = {}
    for href in re.findall(r'href=["\']([^"\'?#]+)', r.text):
        name = unquote(href.rstrip("/").split("/")[-1])
        stem, ext = Path(name).stem, Path(name).suffix.lower()
        if ext in PREFERENCE:
            if stem not in found or PREFERENCE.index(ext) < PREFERENCE.index(Path(found[stem][0]).suffix.lower()):
                found[stem] = (name, urljoin(url, href))
    return found


def _total_from(r, data):
    cr = r.headers.get("Content-Range", "")
    m = re.search(r"/(\d+)\s*$", cr)
    if m:
        return int(m.group(1))
    if r.status_code == 200 and r.headers.get("Content-Length") and "Content-Encoding" not in r.headers:
        return int(r.headers["Content-Length"])
    if len(data) >= 8 and data[:4] == b"RIFF":
        return struct.unpack("<I", bytes(data[4:8]))[0] + 8
    return None


def fetch(session, url, referer, log=None, max_requests=20000):
    """Download url completely, using range requests if the server sends it in pieces."""
    data, total, stalls = bytearray(), None, 0
    headers = {"Referer": referer, "Accept": "audio/*,*/*;q=0.8"}
    for n in range(max_requests):
        h = dict(headers, Range=f"bytes={len(data)}-")
        r = session.get(url, headers=h, timeout=300)
        check_login(r)
        if r.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {r.status_code}")
        chunk = r.content
        if log:
            log(f"  request {n + 1}: HTTP {r.status_code}, Content-Type={r.headers.get('Content-Type')}, "
                f"Content-Length={r.headers.get('Content-Length')}, Content-Range={r.headers.get('Content-Range')}, "
                f"Accept-Ranges={r.headers.get('Accept-Ranges')}, got {len(chunk)} bytes")
        if r.status_code == 200 and data:
            if len(chunk) <= len(data):        # server ignores Range and keeps resending the start
                stalls += 1
                if stalls >= 3:
                    break
                continue
            data = bytearray(chunk)
        else:
            data += chunk
        total = total or _total_from(r, data)
        if total and len(data) >= total:
            break
        if not chunk:
            stalls += 1
            if stalls >= 3:
                break
        elif total is None and r.status_code == 200:
            break
    return bytes(data), total


def valid_audio(path, min_duration):
    """(ok, message) -- file must open as audio and cover the transcript."""
    import soundfile as sf
    if path.stat().st_size < MIN_BYTES:
        return False, f"only {path.stat().st_size} bytes"
    try:
        info = sf.info(str(path))
    except Exception as e:
        return False, f"not readable as audio ({e})"
    if info.duration + 1.0 < min_duration:
        return False, f"{info.duration:.1f}s long but transcript runs to {min_duration:.1f}s"
    return True, f"{info.duration:.1f}s, {info.samplerate} Hz, {info.channels} ch"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cookie", help="Cookie request header from your logged-in browser, in quotes")
    ap.add_argument("--debug", action="store_true", help="download one file and print what the server sends")
    ap.add_argument("--out_dir", default="pitt_audio")
    ap.add_argument("--datasets_dir", default="datasets")
    ap.add_argument("--base_url", default=BASE)
    args = ap.parse_args()
    if not args.cookie:
        sys.exit("Missing --cookie. The media server needs your browser login session; "
                 "see: python download_pitt_audio.py --help")

    s = requests.Session()
    s.headers["User-Agent"] = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "dementia-detection-research-download/2.0")
    s.headers["Cookie"] = args.cookie.strip()
    ids = expected_ids(args.datasets_dir)

    try:
        if args.debug:
            g = "Dementia"
            url = urljoin(args.base_url, f"{g}/cookie/")
            remote = list_folder(s, url)
            print(f"Listing OK: {len(remote)} recordings in {g}/cookie/")
            stem = next(iter(ids[g]))
            name, file_url = remote[stem]
            print(f"Fetching {name} ...")
            data, total = fetch(s, file_url, url, log=print, max_requests=200)
            dest = Path(args.out_dir) / g / "cookie" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            ok, msg = valid_audio(dest, ids[g][stem])
            print(f"\nReceived {len(data):,} bytes (expected {total if total else 'unknown'}): "
                  f"{'VALID' if ok else 'NOT VALID'} -- {msg}")
            if not ok:
                dest.unlink()
                print("Paste the lines above (they contain no login details) so the download can be fixed.")
            else:
                print("Looks good. Run again without --debug to download everything.")
            return

        total_ok, missing_remote, failed = 0, [], []
        for g in GROUPS:
            url = urljoin(args.base_url, f"{g}/cookie/")
            remote = list_folder(s, url)
            if not remote:
                sys.exit(f"Logged in, but no .wav/.mp3 links were found at {url}.")
            out = Path(args.out_dir) / g / "cookie"
            out.mkdir(parents=True, exist_ok=True)
            print(f"{g}: {len(ids[g])} transcripts, {len(remote)} recordings on the server")

            for i, (stem, last_ts) in enumerate(ids[g].items(), 1):
                if stem not in remote:
                    missing_remote.append(f"{g}/{stem}")
                    continue
                name, file_url = remote[stem]
                dest = out / name
                if dest.exists():
                    if valid_audio(dest, last_ts)[0]:
                        total_ok += 1
                        continue
                    dest.unlink()
                try:
                    data, _ = fetch(s, file_url, url)
                    tmp = dest.with_name(dest.name + ".part")
                    tmp.write_bytes(data)
                    tmp.replace(dest)
                    ok, msg = valid_audio(dest, last_ts)
                    if not ok:
                        dest.unlink()
                        raise RuntimeError(msg)
                    total_ok += 1
                except LoginError:
                    raise
                except Exception as e:
                    failed.append(f"{g}/{name}: {e}")
                if i % 25 == 0:
                    print(f"  {g}: {i}/{len(ids[g])}  (valid so far: {total_ok}, failed: {len(failed)})")
                    if total_ok == 0 and len(failed) >= 25:
                        sys.exit("The first 25 downloads all failed, stopping. First error:\n  " + failed[0]
                                 + "\nRun with --debug and paste the output.")
                time.sleep(0.2)          # be gentle with the server
    except LoginError as e:
        sys.exit(f"Login problem: {e}.\nCopy a fresh Cookie value from your browser (see --help) and re-run;"
                 " files already downloaded are kept.")

    print(f"\nDone: {total_ok}/{sum(map(len, ids.values()))} valid recordings in {args.out_dir}/")
    if missing_remote:
        print(f"{len(missing_remote)} transcripts have no recording on the server, e.g. {missing_remote[:5]}")
    if failed:
        print(f"{len(failed)} downloads failed (re-run to retry):")
        for f in failed[:10]:
            print("  " + f)
    if total_ok:
        print(f"\nNext: python multimodal_fusion.py --audio_dir {args.out_dir} --wav2vec2")


if __name__ == "__main__":
    main()
