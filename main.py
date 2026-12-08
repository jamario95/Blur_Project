#!/usr/bin/env python3
"""Blur Studio — local HTTP server and entrypoint."""

import base64
import binascii
import hmac
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

logging.basicConfig(level=logging.INFO, format="[BlurStudio] %(message)s")
log = logging.getLogger("blurstudio")

mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("text/javascript", ".js")

from config import (  # noqa: E402
    APP_NAME,
    APP_VERSION,
    CHECK_CONFIDENCE,
    DEFAULT_THRESHOLD,
    IMAGE_EXTENSIONS,
    MAX_BODY_BYTES,
    MAX_UPLOAD_FILE_BYTES,
    SERVER_CONFIG,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    WEB_DIR,
)
from service import BlurSession, PayloadTooLargeError, threshold_to_sensitivity  # noqa: E402

FILE_CHUNK_BYTES = 1024 * 1024
PRIVATE_FETCH_SITES = (None, "same-origin", "none")

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' blob: data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


def find_free_port(host, start_port=5071, attempts=50):
    """Return the first bindable port starting at start_port (skipping 5060/5061)."""
    for port in range(start_port, start_port + attempts):
        if port in (5060, 5061):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise OSError(f"No free port between {start_port} and {start_port + attempts - 1}")


def choose_folder_dialog(title="Select output folder:"):
    """Native OS folder picker; returns POSIX path string or None."""
    safe_title = re.sub(r"[\x00-\x1f]", " ", str(title or "Select output folder:"))[:120]
    if sys.platform == "darwin":
        cmd = [
            "osascript",
            "-e", "on run argv",
            "-e", "return POSIX path of (choose folder with prompt (item 1 of argv))",
            "-e", "end run",
            safe_title,
        ]
        env = None
    elif sys.platform == "win32":
        ps_script = (
            '[System.Reflection.Assembly]::LoadWithPartialName("System.windows.forms") | Out-Null; '
            '$d = New-Object System.Windows.Forms.FolderBrowserDialog; '
            '$d.Description = $env:BLURSTUDIO_DIALOG_TITLE; '
            'if ($d.ShowDialog() -eq "OK") { Write-Output $d.SelectedPath }'
        )
        cmd = ["powershell", "-NoProfile", "-Command", ps_script]
        env = dict(os.environ, BLURSTUDIO_DIALOG_TITLE=safe_title)
    else:
        cmd = ["zenity", "--file-selection", "--directory", f"--title={safe_title}"]
        env = None

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    if res.returncode != 0:
        return None
    return res.stdout.strip().rstrip("/") or None


def choose_onnx_file_dialog(title="Select NudeNet 640m.onnx model file:"):
    """Native OS file picker for .onnx model files; returns POSIX path string or None."""
    safe_title = re.sub(r"[\x00-\x1f]", " ", str(title or "Select ONNX model:"))[:120]
    if sys.platform == "darwin":
        cmd = [
            "osascript",
            "-e", "on run argv",
            "-e", 'return POSIX path of (choose file with prompt (item 1 of argv) of type {"onnx"})',
            "-e", "end run",
            safe_title,
        ]
        env = None
    elif sys.platform == "win32":
        ps_script = (
            '[System.Reflection.Assembly]::LoadWithPartialName("System.windows.forms") | Out-Null; '
            '$d = New-Object System.Windows.Forms.OpenFileDialog; '
            '$d.Title = $env:BLURSTUDIO_DIALOG_TITLE; '
            '$d.Filter = "ONNX models (*.onnx)|*.onnx"; '
            'if ($d.ShowDialog() -eq "OK") { Write-Output $d.FileName }'
        )
        cmd = ["powershell", "-NoProfile", "-Command", ps_script]
        env = dict(os.environ, BLURSTUDIO_DIALOG_TITLE=safe_title)
    else:
        cmd = ["zenity", "--file-selection", "--file-filter=*.onnx", f"--title={safe_title}"]
        env = None

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def open_in_file_manager(folder):
    if sys.platform == "darwin":
        subprocess.run(["open", str(folder)], check=False)
    elif sys.platform == "win32":
        os.startfile(str(folder))
    else:
        subprocess.run(["xdg-open", str(folder)], check=False)


def parse_multipart_files(content_type_header, body_bytes):
    """Extract uploaded files from a multipart/form-data body without legacy `cgi`.

    Returns list of (filename, file_bytes). Raises ValueError on malformed multipart body.
    """
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type_header, re.IGNORECASE)
    if not match:
        raise ValueError("Missing multipart boundary")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    delimiter = b"--" + boundary

    parts = body_bytes.split(delimiter)
    if len(parts) < 3:
        raise ValueError("Malformed multipart payload")

    files = []
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]

        sep_idx = part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = part.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        header_blob = part[:sep_idx].decode("utf-8", errors="replace")
        content = part[sep_idx + sep_len:]
        if content.endswith(b"\r\n"):
            content = content[:-2]
        elif content.endswith(b"\n"):
            content = content[:-1]

        fn_match = re.search(r'filename="([^"]*)"', header_blob)
        if fn_match and fn_match.group(1):
            files.append((fn_match.group(1), content))
    return files


class BadRequest(Exception):
    """HTTP error raised inside request handlers."""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


class BlurStudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, session, csrf_token):
        self.session = session
        self.csrf_token = csrf_token
        super().__init__(server_address, handler_class)


class BlurStudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler: static UI + token-protected REST API."""

    def log_message(self, format, *args):
        return

    def _allowed_hosts(self):
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _host_ok(self):
        return (self.headers.get("Host") or "").lower() in self._allowed_hosts()

    def _fetch_site_ok(self):
        return self.headers.get("Sec-Fetch-Site") in PRIVATE_FETCH_SITES

    def _origin_ok(self):
        origin = self.headers.get("Origin")
        if origin is not None:
            return origin.lower() in {f"http://{h}" for h in self._allowed_hosts()}
        return self._fetch_site_ok()

    def _token_ok(self):
        provided = self.headers.get("X-BlurStudio-Token") or ""
        return bool(provided) and hmac.compare_digest(provided, self.server.csrf_token)

    def send_security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP_HEADER)

    def send_json(self, data, status_code=200, download_filename=None):
        pretty = download_filename is not None
        body = json.dumps(data, indent=2 if pretty else None, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download_filename:
            safe_dl = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(download_filename).name).strip("._") or "report.json"
            self.send_header("Content-Disposition", f'attachment; filename="{safe_dl}"')
        self.send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body, content_type, cache_control="no-store"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, filepath, mime_type=None, cache_control="no-cache"):
        path = Path(filepath)
        if not path.is_file():
            return self.send_error(404, "File not found")
        mime_type = mime_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        try:
            size = path.stat().st_size
            with open(path, "rb") as f:
                self.send_response(200)
                self.send_header("Content-Type", mime_type)
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", cache_control)
                self.send_security_headers()
                self.end_headers()
                shutil.copyfileobj(f, self.wfile, FILE_CHUNK_BYTES)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError:
            log.exception("Failed serving %s", path)
            self.send_error(500, "Error reading file")

    def serve_index(self):
        try:
            html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        except OSError:
            return self.send_error(404, "index.html not found")
        rendered = (
            html.replace("{{APP_VERSION}}", APP_VERSION)
            .replace("{{CSRF_TOKEN}}", self.server.csrf_token)
        )
        self.send_bytes(rendered.encode("utf-8"), "text/html; charset=utf-8", "no-cache, no-store, must-revalidate")

    def _read_body_bytes(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise BadRequest("Content-Length header is required", 411)
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise BadRequest("Invalid Content-Length", 400) from exc
        if length < 0:
            raise BadRequest("Invalid Content-Length", 400)
        if length > MAX_BODY_BYTES:
            raise BadRequest(f"Upload exceeds {MAX_BODY_BYTES // (1024 * 1024)} MB request limit", 413)
        return self.rfile.read(length) if length else b""

    def _read_json_body(self):
        raw = self._read_body_bytes()
        if not raw.strip():
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequest(f"Invalid JSON: {exc}", 400) from exc
        if not isinstance(payload, dict):
            raise BadRequest("JSON body must be an object", 400)
        return payload

    def _require_state_auth(self):
        if not self._host_ok():
            self.send_json({"error": "Forbidden host"}, status_code=403)
            return False
        if not self._origin_ok() or not self._token_ok():
            self.send_json({"error": "Invalid or missing CSRF token"}, status_code=403)
            return False
        return True

    # ------------------------------------------------------------------
    # GET
    # ------------------------------------------------------------------
    def do_GET(self):
        if not self._host_ok():
            return self.send_error(403, "Forbidden host")

        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if (path.startswith("/api/") or path.startswith("/preview/")) and not self._fetch_site_ok():
            return self.send_error(403, "Cross-site request blocked")

        try:
            if path in ("/", "/index.html"):
                return self.serve_index()
            if path.startswith("/static/"):
                return self._get_static(path[len("/static/"):])
            if path == "/api/config":
                return self._get_config()
            if path == "/api/settings":
                return self.send_json({"settings": self.server.session.get_settings()})
            if path == "/api/images":
                return self.send_json({"images": self.server.session.list_images()})
            if path == "/api/reports":
                download = query.get("download", ["0"])[0] == "1"
                return self.send_json(
                    self.server.session.get_all_reports(),
                    download_filename="blurstudio_reports.json" if download else None,
                )
            m_rep = re.fullmatch(r"/api/images/([a-zA-Z0-9_-]+)/report", path)
            if m_rep:
                report = self.server.session.get_image_report(m_rep.group(1))
                if report is None:
                    return self.send_json({"error": "Image not found"}, status_code=404)
                download = query.get("download", ["0"])[0] == "1"
                stem = Path(report["image"]["filename"]).stem or report["image"]["id"]
                return self.send_json(
                    report,
                    download_filename=f"{stem}_report.json" if download else None,
                )
            if path.startswith("/preview/"):
                return self._get_preview(path)
            return self.send_error(404, "Not found")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            log.exception("GET %s failed", path)
            self.send_error(500, "Internal server error")

    def _get_static(self, rel_path):
        web_root = WEB_DIR.resolve()
        try:
            target = (web_root / rel_path).resolve()
        except ValueError:
            return self.send_error(403, "Forbidden")
        if not target.is_relative_to(web_root):
            return self.send_error(403, "Forbidden")
        return self.serve_file(target)

    def _get_config(self):
        sess = self.server.session
        self.send_json({
            "app_name": APP_NAME,
            "version": APP_VERSION,
            "model_available": sess.detector.available,
            "model_error": sess.detector.error,
            "model_640_available": sess.model_640_available,
            "pose_model_available": sess.pose_detector.available,
            "pose_model_error": sess.pose_detector.error,
            "seg_model_available": sess.segmenter.available,
            "seg_model_error": sess.segmenter.error,
            "default_threshold": DEFAULT_THRESHOLD,
            "default_sensitivity": threshold_to_sensitivity(DEFAULT_THRESHOLD),
            "threshold_min": THRESHOLD_MIN,
            "threshold_max": THRESHOLD_MAX,
            "check_confidence": CHECK_CONFIDENCE,
            "allowed_extensions": sorted(IMAGE_EXTENSIONS),
            "max_upload_bytes": MAX_UPLOAD_FILE_BYTES,
            "output_dir": sess.output_dir,
            "settings": sess.get_settings(),
            "excluded_classes": ["MALE_BREAST_EXPOSED"],
        })

    def _get_preview(self, path):
        parts = [p for p in path.split("/") if p]
        # /preview/<id>/<kind>
        if len(parts) != 3:
            return self.send_error(404, "Preview not found")
        _, image_id, kind = parts
        rec = self.server.session.get_record(image_id)
        if rec is None:
            return self.send_error(404, "Image not found")
        mapping = {
            "orig": rec.orig_preview_path,
            "blurred": rec.blurred_preview_path,
            "thumb": rec.blurred_thumb_path,
        }
        target = mapping.get(kind)
        if target is None or not target.is_file():
            return self.send_error(404, "Preview not found")
        self.serve_file(target, "image/jpeg", cache_control="private, no-store")

    # ------------------------------------------------------------------
    # State-changing methods (POST / DELETE)
    # ------------------------------------------------------------------
    def do_POST(self):
        if not self._require_state_auth():
            return
        path = urlparse(self.path).path
        try:
            if path == "/api/images":
                return self._post_images()
            if path == "/api/settings":
                return self._post_settings()
            if path == "/api/load-model":
                return self._post_load_model()
            if path == "/api/sensitivity":
                return self._post_sensitivity()
            m_sens = re.fullmatch(r"/api/images/([a-zA-Z0-9_-]+)/sensitivity", path)
            if m_sens:
                return self._post_sensitivity(m_sens.group(1))
            m_reg = re.fullmatch(r"/api/images/([a-zA-Z0-9_-]+)/regions", path)
            if m_reg:
                return self._post_regions(m_reg.group(1))
            m_del = re.fullmatch(r"/api/images/([a-zA-Z0-9_-]+)/delete", path)
            if m_del:
                return self._delete_image(m_del.group(1))
            if path == "/api/clear":
                self.server.session.clear()
                return self.send_json({"success": True})
            if path == "/api/save":
                return self._post_save()
            if path == "/api/output-dir":
                return self._post_output_dir()
            if path == "/api/choose-folder":
                return self._post_choose_folder()
            if path == "/api/open-folder":
                return self._post_open_folder()
            return self.send_json({"error": "Endpoint not found"}, status_code=404)
        except BadRequest as exc:
            return self.send_json({"error": str(exc)}, status_code=exc.status_code)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            log.exception("POST %s failed", path)
            return self.send_json({"error": f"Internal error: {exc}"}, status_code=500)

    def do_DELETE(self):
        if not self._require_state_auth():
            return
        path = urlparse(self.path).path
        m_del = re.fullmatch(r"/api/images/([a-zA-Z0-9_-]+)", path)
        if m_del:
            return self._delete_image(m_del.group(1))
        if path == "/api/images":
            self.server.session.clear()
            return self.send_json({"success": True})
        return self.send_json({"error": "Endpoint not found"}, status_code=404)

    def _post_images(self):
        content_type_full = self.headers.get("Content-Type") or ""
        mime = content_type_full.split(";")[0].strip().lower()
        body = self._read_body_bytes()

        items = []
        if mime == "multipart/form-data":
            try:
                items = parse_multipart_files(content_type_full, body)
            except ValueError as exc:
                raise BadRequest(str(exc), 400) from exc
        elif mime == "application/json":
            try:
                payload = json.loads(body.decode("utf-8")) if body.strip() else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequest(f"Invalid JSON: {exc}", 400) from exc
            if not isinstance(payload, dict):
                raise BadRequest("JSON body must be an object", 400)
            raw_files = payload.get("files") if isinstance(payload.get("files"), list) else [payload]
            for entry in raw_files:
                if not isinstance(entry, dict):
                    continue
                fname = entry.get("filename") or ""
                b64 = str(entry.get("data_base64") or "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                try:
                    raw = base64.b64decode(b64, validate=True) if b64 else b""
                except (binascii.Error, ValueError) as exc:
                    raise BadRequest(f"Invalid base64 image data: {exc}", 400) from exc
                if fname:
                    items.append((fname, raw))
        else:
            raise BadRequest("Expected multipart/form-data or application/json", 415)

        if not items:
            raise BadRequest("No files provided", 400)

        added = []
        errors = []
        too_large = False
        for fname, raw_bytes in items:
            try:
                added.append(self.server.session.add_image(fname, raw_bytes))
            except PayloadTooLargeError as exc:
                too_large = True
                errors.append({"filename": fname, "error": str(exc)})
            except ValueError as exc:
                errors.append({"filename": fname, "error": str(exc)})

        if not added and errors:
            status = 413 if too_large else 400
            return self.send_json({"error": errors[0]["error"], "errors": errors}, status_code=status)
        return self.send_json({"images": added, "errors": errors}, status_code=200)

    def _post_sensitivity(self, image_id=None):
        payload = self._read_json_body()
        target_id = image_id or payload.get("image_id")
        if not target_id:
            raise BadRequest("image_id is required", 400)
        try:
            updated = self.server.session.update_sensitivity(
                target_id,
                threshold=payload.get("threshold"),
                sensitivity=payload.get("sensitivity"),
            )
        except KeyError:
            return self.send_json({"error": "Image not found"}, status_code=404)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, status_code=400)
        return self.send_json({"image": updated})

    def _post_settings(self):
        payload = self._read_json_body()
        try:
            settings, images = self.server.session.update_settings(
                payload,
                reset=bool(payload.get("reset")),
            )
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, status_code=400)
        return self.send_json({"success": True, "settings": settings, "images": images})

    def _post_regions(self, image_id):
        payload = self._read_json_body()
        try:
            updated = self.server.session.update_regions(image_id, payload)
        except KeyError:
            return self.send_json({"error": "Image not found"}, status_code=404)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, status_code=400)
        return self.send_json({"image": updated})

    def _post_load_model(self):
        payload = self._read_json_body()
        model_path = str(payload.get("path") or "").strip()
        if not model_path:
            chosen = choose_onnx_file_dialog()
            if not chosen:
                return self.send_json({"success": False, "cancelled": True})
            model_path = chosen
        try:
            settings, images = self.server.session.load_model_640(model_path)
        except ValueError as exc:
            return self.send_json({"success": False, "error": str(exc)}, status_code=400)
        return self.send_json({
            "success": True,
            "model_640_available": True,
            "settings": settings,
            "images": images,
        })

    def _delete_image(self, image_id):
        if self.server.session.remove_image(image_id):
            return self.send_json({"success": True, "id": image_id})
        return self.send_json({"error": "Image not found"}, status_code=404)

    def _post_save(self):
        payload = self._read_json_body()
        try:
            result = self.server.session.save_images(
                payload.get("output_dir"),
                image_id=payload.get("image_id"),
            )
        except KeyError:
            return self.send_json({"error": "Image not found"}, status_code=404)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, status_code=400)
        return self.send_json(result)

    def _post_output_dir(self):
        payload = self._read_json_body()
        try:
            folder = self.server.session.set_output_dir(payload.get("output_dir"))
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, status_code=400)
        return self.send_json({"success": True, "output_dir": folder})

    def _post_choose_folder(self):
        payload = self._read_json_body()
        try:
            chosen = choose_folder_dialog(payload.get("title"))
        except Exception as exc:
            return self.send_json({"success": False, "error": str(exc)}, status_code=500)
        if chosen:
            try:
                self.server.session.set_output_dir(chosen)
            except ValueError as exc:
                return self.send_json({"success": False, "error": str(exc)}, status_code=400)
            return self.send_json({"success": True, "path": chosen})
        return self.send_json({"success": False, "cancelled": True})

    def _post_open_folder(self):
        payload = self._read_json_body()
        folder = str(payload.get("folder_path") or "").strip() or self.server.session.output_dir
        if not folder:
            return self.send_json({"error": "No output folder selected"}, status_code=400)
        path = Path(folder).expanduser()
        if not path.is_dir():
            return self.send_json({"error": f"Folder does not exist: {folder}"}, status_code=404)
        open_in_file_manager(path)
        return self.send_json({"success": True, "opened": str(path)})


def open_browser(url):
    """Open URL in Chrome/Chromium when available, otherwise system default browser."""
    if sys.platform == "darwin":
        for flag, target in (
            ("-b", "com.google.Chrome"),
            ("-a", "Google Chrome"),
            ("-a", "Chromium"),
            ("-a", "Brave Browser"),
        ):
            try:
                res = subprocess.run(["open", flag, target, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if res.returncode == 0:
                    return
            except OSError:
                continue
    try:
        webbrowser.open(url)
    except Exception as exc:
        log.warning("Could not open browser automatically: %s", exc)


def create_server(host=None, port=None, session=None):
    host = host or SERVER_CONFIG["host"]
    chosen_port = port if port is not None else find_free_port(host, SERVER_CONFIG["port"])
    sess = session if session is not None else BlurSession()
    token = secrets.token_urlsafe(32)
    httpd = BlurStudioHTTPServer((host, chosen_port), BlurStudioRequestHandler, sess, token)
    return httpd


def main():
    host = SERVER_CONFIG["host"]
    try:
        port = find_free_port(host, SERVER_CONFIG["port"])
    except OSError as exc:
        log.error("%s", exc)
        sys.exit(1)

    session = BlurSession()
    httpd = create_server(host=host, port=port, session=session)
    app_url = f"http://{host}:{port}/"

    print("=" * 60)
    print(f"  {APP_NAME} v{APP_VERSION} — Local Privacy Blur")
    print("=" * 60)
    print(f"  Server:   {app_url}")
    print(f"  Detector: {'Loaded' if session.detector.available else session.detector.error}")
    print(f"  640m:     {'Loaded' if session.model_640_available else 'Not present (optional)'}")
    print(f"  Pose:     {'Loaded' if session.pose_detector.available else session.pose_detector.error}")
    print(f"  Seg:      {'Loaded' if session.segmenter.available else session.segmenter.error}")
    print("=" * 60)

    if os.environ.get("BLURSTUDIO_NO_BROWSER") != "1":
        threading.Timer(0.5, open_browser, args=[app_url]).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down Blur Studio...")
    finally:
        httpd.server_close()
        session.close()


if __name__ == "__main__":
    main()
