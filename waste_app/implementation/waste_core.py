"""
Core (UI-free) logic for "Intelligent Waste Classification and Bin-Filling Analysis".

* Monitor   - bins, fill-% maths, smoothing, alerts, reading log
* parsers   - turn CSV rows / MQTT messages / HTTP JSON into sensor readings
* MQTTFeed  - background subscriber for real ESP32 + ultrasonic sensors
* classifier - ONNX MobileNetV2 (converted from the trained Keras model)
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import re
import threading
import uuid
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model" / "waste_classifier.onnx"
CLASSES: list[str] = json.loads((ROOT / "model" / "class_names.json").read_text())
METRICS: dict = json.loads((ROOT / "model" / "metrics.json").read_text())

GROUP = {
    "Cardboard": "Recyclable",
    "Food Organics": "Biodegradable",
    "Glass": "Recyclable",
    "Metal": "Recyclable",
    "Miscellaneous Trash": "Non-recyclable",
    "Paper": "Recyclable",
    "Plastic": "Recyclable (selected plastic)",
    "Textile Trash": "Non-recyclable",
    "Vegetation": "Biodegradable",
}


def group_css(g: str) -> str:
    """Pill colour class: g = green (bio), b = blue (recyclable), o = orange (non-recyclable)."""
    return "g" if g.startswith("Bio") else "b" if g.startswith("Rec") else "o"


# --------------------------------------------------------------------------- time
def _tz():
    name = os.environ.get("APP_TZ", "Asia/Kolkata")
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:  # tzdata missing -> UTC
        return timezone.utc


TZ = _tz()


def now() -> datetime:
    return datetime.now(TZ)


# --------------------------------------------------------------------------- maths
def clamp(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, v))


def fill_pct(H: float, D: float) -> float:
    """Fill % = ((H - D) / H) x 100, clamped to 0..100."""
    return clamp((H - D) / H * 100.0, 0.0, 100.0)


# --------------------------------------------------------------------------- monitor
@dataclass
class Bin:
    name: str
    H: float = 40.0
    hist: list = field(default_factory=list)   # raw fill % per reading
    dist: list = field(default_factory=list)   # raw distance D (cm) per reading
    ts: list = field(default_factory=list)     # datetime per reading
    H_locked: bool = False                     # True when the data source supplied its own height
    items: int = 0                             # classified items logged to this bin
    last_d: Optional[float] = None
    last_seen: Optional[datetime] = None


class Monitor:
    """Holds every bin and the reading log; mirrors the logic of the original HTML demo."""

    MAX_POINTS = 120      # history kept per bin
    MAX_LOG = 5000        # readings kept in the log

    def __init__(self, H: float = 40.0, window: int = 5, th: float = 80.0):
        self.H, self.window, self.th = H, window, th
        self.bins: list[Bin] = []
        self.rlog: list[dict] = []            # newest first
        self.n_readings = 0
        self.n_ignored = 0
        self.last_reading_at: Optional[datetime] = None

    # ---- lookup
    @staticmethod
    def _key(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(name).lower())

    def find(self, name: str) -> Optional[Bin]:
        k = self._key(name)
        return next((b for b in self.bins if self._key(b.name) == k), None)

    def ensure(self, name: str, H: Optional[float] = None) -> Bin:
        b = self.find(name)
        if b is None:
            clean = re.sub(r"\s+", " ", str(name).replace("_", " ").strip()) or "Bin"
            b = Bin(name=clean, H=H or self.H)
            self.bins.append(b)
        if H and H > 0:
            b.H, b.H_locked = float(H), True
        return b

    # ---- derived values
    def pct(self, b: Bin) -> Optional[float]:
        h = b.hist[-self.window:]
        return sum(h) / len(h) if h else None

    def cur_d(self, b: Bin) -> Optional[float]:
        p = self.pct(b)
        return None if p is None else b.H - p / 100.0 * b.H

    def status(self, p: Optional[float]) -> str:
        if p is None:
            return "idle"
        if p >= min(self.th + 10, 95):
            return "full"
        if p >= self.th:
            return "warn"
        return "ok"

    @staticmethod
    def label(s: str) -> str:
        return {"full": "Collect now", "warn": "Over threshold", "ok": "Normal", "idle": "Waiting for data"}[s]

    def over_threshold(self) -> list[Bin]:
        out = [b for b in self.bins if (self.pct(b) or 0) >= self.th and b.hist]
        return sorted(out, key=lambda b: -(self.pct(b) or 0))

    # ---- ingest
    def add_reading(self, name: str, d: float, H: Optional[float] = None,
                    t: Optional[datetime] = None) -> Optional[float]:
        """Add one distance reading D (cm). Invalid values (NaN, <= 0: no echo) are ignored."""
        try:
            d = float(d)
        except (TypeError, ValueError):
            self.n_ignored += 1
            return None
        if not math.isfinite(d) or d <= 0:
            self.n_ignored += 1
            return None
        b = self.ensure(name, H)
        t = t or now()
        b.hist.append(fill_pct(b.H, d))
        b.dist.append(d)
        b.ts.append(t)
        if len(b.hist) > self.MAX_POINTS:
            del b.hist[0], b.dist[0], b.ts[0]
        b.last_d, b.last_seen = d, t
        p = self.pct(b)
        self.rlog.insert(0, {"t": t, "bin": b.name, "d": d, "fill": p, "status": self.status(p)})
        del self.rlog[self.MAX_LOG:]
        self.n_readings += 1
        self.last_reading_at = now()
        return p

    # ---- demo data & simulation (same behaviour as the HTML prototype)
    def seed_demo(self):
        self.bins.clear(); self.rlog.clear()
        demo = [("Academic Block A", [30, 27, 24, 21, 18]), ("Canteen", [20, 15, 12, 9, 7]),
                ("Library", [36, 35, 33, 32, 31]), ("Hostel Block", [26, 22, 19, 16, 14])]
        t0 = now()
        for name, ds in demo:
            b = Bin(name=name, H=self.H)
            for i, d in enumerate(ds):
                b.hist.append(fill_pct(b.H, d))
                b.dist.append(float(d))
                b.ts.append(t0 - timedelta(minutes=2 * (len(ds) - i)))
            b.last_d = ds[-1]
            b.last_seen = b.ts[-1]
            self.bins.append(b)

    def sim_tick(self):
        for b in self.bins:
            if b.hist:
                d = clamp(self.cur_d(b) - random.random() * 1.4 + 0.2 * random.random(), 2, b.H)
                self.add_reading(b.name, d)

    def add_waste(self, name: Optional[str] = None, amount_cm: float = 6.0) -> Optional[str]:
        """Add waste to a bin.

        Args:
            name: Bin name to target (if None, chooses randomly from bins with history)
            amount_cm: Amount of waste to add (cm), subtracted from current distance
        """
        b = self.find(name) if name else None
        if b is None:
            cands = [bins_b for bins_b in self.bins if bins_b.hist]
            if not cands:
                return None
            b = random.choice(cands)
        new_d = clamp(self.cur_d(b) - float(amount_cm), 2, b.H)
        self.add_reading(b.name, new_d)
        return b.name

    def collect(self, name: str):
        """Mark a bin as emptied by the collection crew."""
        b = self.find(name)
        if b:
            b.hist, b.dist, b.ts = [0.0], [b.H], [now()]
            b.last_d, b.last_seen = b.H, now()
            self.rlog.insert(0, {"t": now(), "bin": b.name, "d": b.H, "fill": 0.0, "status": "ok"})

    def set_height(self, H: float):
        """New global bin height: re-derive fill % of every bin whose height was not set by the data."""
        self.H = float(H)
        for b in self.bins:
            if not b.H_locked and b.H != self.H:
                b.H = self.H
                b.hist = [fill_pct(b.H, d) for d in b.dist]

    def reset(self):
        self.bins.clear(); self.rlog.clear()
        self.n_readings = self.n_ignored = 0
        self.last_reading_at = None


# --------------------------------------------------------------------------- parsers
BIN_KEYS = ("bin", "bin_name", "bin_id", "name", "location", "id")
D_KEYS = ("distance_cm", "distance", "dist_cm", "d_cm", "d", "dist")
H_KEYS = ("height_cm", "bin_height_cm", "h_cm", "h", "height")
T_KEYS = ("timestamp", "time", "datetime", "created_at", "ts", "date")


def _norm(k) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(k).strip().lower()).strip("_")


def _first(d: dict, keys):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _num(v) -> Optional[float]:
    try:
        x = float(str(v).strip().replace(",", "."))
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _time(v) -> Optional[datetime]:
    if v in (None, ""):
        return None
    try:
        if isinstance(v, (int, float)) or re.fullmatch(r"\d{9,13}(\.\d+)?", str(v)):
            x = float(v)
            return datetime.fromtimestamp(x / 1000 if x > 1e11 else x, TZ)
        s = str(v).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return dt.astimezone(TZ) if dt.tzinfo else dt.replace(tzinfo=TZ)
    except Exception:
        return None


def parse_record(obj: dict, default_bin: str = "Bin 1") -> Optional[dict]:
    """One sensor record (dict with flexible key names) -> {bin, d, H, t} or None."""
    o = {_norm(k): v for k, v in obj.items()}
    d = _num(_first(o, D_KEYS))
    if d is None:
        return None
    name = _first(o, BIN_KEYS)
    return {"bin": str(name) if name is not None else default_bin, "d": d,
            "H": _num(_first(o, H_KEYS)), "t": _time(_first(o, T_KEYS))}


def parse_csv_records(df) -> tuple[list[dict], int]:
    """DataFrame -> (records, n_bad_rows). Needs a distance column; bin/height/time optional."""
    recs, bad = [], 0
    for row in df.to_dict("records"):
        r = parse_record(row)
        if r is None:
            bad += 1
        else:
            recs.append(r)
    return recs, bad


def parse_mqtt_message(topic: str, payload: bytes | str, base: str = "") -> Optional[dict]:
    """
    Accepts either
      * JSON  {"bin": "Canteen", "distance_cm": 12.3, "height_cm": 40}
      * a bare number (cm); the bin name is then the last topic segment
    """
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", "ignore")
    payload = payload.strip()
    suffix = topic[len(base):].strip("/") if base and topic.startswith(base) else topic
    fallback = (suffix.split("/")[-1] if suffix else topic.split("/")[-1]) or "Bin 1"
    if payload.startswith("{"):
        try:
            return parse_record(json.loads(payload), default_bin=fallback)
        except json.JSONDecodeError:
            return None
    d = _num(payload)
    return None if d is None else {"bin": fallback, "d": d, "H": None, "t": None}


def parse_http_json(data, bin_names: list[str]) -> tuple[list[dict], Optional[str]]:
    """
    Generic REST payloads. Supports
      * {"bin":..., "distance_cm":...}  or a list of such objects
      * {"readings": [...]} / {"data": [...]} / {"feeds": [...]}  (list wrapped in an object)
      * ThingSpeak:  {"created_at":..., "entry_id":..., "field1": "12.3", "field2": ...}
        (field N -> Nth bin name)
    Returns (records, dedupe_token). The token identifies the sample so the same one is not
    ingested twice when the endpoint (e.g. ThingSpeak 'last.json') has not changed.
    """
    if isinstance(data, dict):
        for k in ("readings", "data", "feeds", "items"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
    items = data if isinstance(data, list) else [data]
    recs, token = [], None
    for it in items:
        if not isinstance(it, dict):
            continue
        fields = sorted((k for k in it if re.fullmatch(r"field\d+", str(k))), key=lambda k: int(k[5:]))
        if fields:
            t = _time(it.get("created_at"))
            token = str(it.get("entry_id") or it.get("created_at") or "") or token
            for i, f in enumerate(fields):
                d = _num(it[f])
                if d is not None:
                    recs.append({"bin": bin_names[i] if i < len(bin_names) else f"Bin {i + 1}",
                                 "d": d, "H": None, "t": t})
            continue
        r = parse_record(it)
        if r:
            recs.append(r)
            token = str(_first({_norm(k): v for k, v in it.items()}, T_KEYS) or "") or token
    return recs, token


def fetch_http(url: str, bearer: str = "", timeout: float = 6.0):
    """GET a JSON endpoint (REST gateway, ThingSpeak, Firebase export ...)."""
    import requests

    headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- MQTT feed
class MQTTFeed:
    """Background MQTT subscriber. Thread-safe; sessions read new messages by sequence number."""

    def __init__(self, host: str, port: int, base_topic: str, username: str = "",
                 password: str = "", tls: bool = False):
        import paho.mqtt.client as mqtt

        self.host, self.port = host, int(port)
        self.base = base_topic.strip().rstrip("/#").rstrip("/")
        self.sub_topic = self.base + "/#"
        self.msgs: deque = deque(maxlen=2000)
        self.seq = 0
        self.lock = threading.Lock()
        self.connected = False
        self.error: Optional[str] = None
        self.n_bad = 0

        cid = f"waste-dashboard-{uuid.uuid4().hex[:8]}"
        api = getattr(mqtt, "CallbackAPIVersion", None)
        self.client = mqtt.Client(api.VERSION2, client_id=cid) if api else mqtt.Client(client_id=cid)
        if username:
            self.client.username_pw_set(username, password or None)
        if tls:
            self.client.tls_set()
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self.client.reconnect_delay_set(1, 30)
        self.client.connect_async(self.host, self.port, keepalive=30)
        self.client.loop_start()

    # paho 1.x and 2.x pass different argument lists -> accept both
    def _on_connect(self, client, userdata, flags, rc, properties=None):
        ok = (rc == 0) if isinstance(rc, int) else not getattr(rc, "is_failure", False)
        self.connected = bool(ok)
        self.error = None if ok else f"Connection refused ({rc})"
        if ok:
            client.subscribe(self.sub_topic, qos=0)

    def _on_disconnect(self, *args):
        self.connected = False

    def _on_message(self, client, userdata, msg):
        rec = parse_mqtt_message(msg.topic, msg.payload, self.base)
        if rec is None:
            self.n_bad += 1
            return
        rec["t"] = rec.get("t") or now()
        with self.lock:
            self.seq += 1
            self.msgs.append((self.seq, rec))

    def since(self, seq: int) -> tuple[list[dict], int]:
        with self.lock:
            new = [r for s, r in self.msgs if s > seq]
            return new, self.seq

    def publish_test(self, bin_name: str, d: float, H: float = 40.0):
        payload = json.dumps({"bin": bin_name, "distance_cm": round(float(d), 1), "height_cm": H})
        topic = f"{self.base}/{re.sub(r'[^A-Za-z0-9_-]+', '_', bin_name)}"
        return self.client.publish(topic, payload, qos=0)

    def close(self):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass


# --------------------------------------------------------------------------- classifier
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_IMG_BYTES = 10 * 1024 * 1024
MIN_SIDE = 100


def resize_bilinear(img: np.ndarray, out: int = 224) -> np.ndarray:
    """Bilinear resize with half-pixel centres (same as tf.image.resize used in training)."""
    h, w, _ = img.shape
    ys = (np.arange(out) + 0.5) * h / out - 0.5
    xs = (np.arange(out) + 0.5) * w / out - 0.5
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    wy, wx = (ys - y0).astype(np.float32), (xs - x0).astype(np.float32)
    y1c, x1c = np.clip(y0 + 1, 0, h - 1), np.clip(x0 + 1, 0, w - 1)
    y0c, x0c = np.clip(y0, 0, h - 1), np.clip(x0, 0, w - 1)
    rows0, rows1 = img[y0c], img[y1c]
    a, b = rows0[:, x0c].astype(np.float32), rows0[:, x1c].astype(np.float32)
    c, d = rows1[:, x0c].astype(np.float32), rows1[:, x1c].astype(np.float32)
    wxe, wye = wx[None, :, None], wy[:, None, None]
    return (a * (1 - wxe) + b * wxe) * (1 - wye) + (c * (1 - wxe) + d * wxe) * wye


def load_image(data: bytes):
    """Validate + decode. Returns (PIL image | None, error message | None)."""
    from PIL import Image, ImageOps

    if len(data) > MAX_IMG_BYTES:
        return None, "Image is larger than 10 MB. Choose a smaller photo."
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return None, "This file could not be read as an image (use JPG or PNG)."
    if min(im.size) < MIN_SIDE:
        return None, "Image is too small (under 100 px). Use a clearer photo."
    return im, None


def load_session():
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(MODEL_PATH), so, providers=["CPUExecutionProvider"])


def predict(session, images: list, batch: int = 32) -> np.ndarray:
    """images: list of PIL RGB images -> (N, 9) softmax probabilities.
    Preprocessing (scale to [-1, 1]) is baked into the ONNX graph, so raw 0-255 pixels go in."""
    outs = []
    for i in range(0, len(images), batch):
        x = np.stack([resize_bilinear(np.asarray(im, dtype=np.uint8)) for im in images[i:i + batch]])
        outs.append(session.run(None, {"image": x.astype(np.float32)})[0])
    return np.concatenate(outs) if outs else np.zeros((0, len(CLASSES)), np.float32)


# --------------------------------------------------------------------------- batch / dataset
def _class_from_folder(name: str) -> Optional[int]:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    for i, c in enumerate(CLASSES):
        if re.sub(r"[^a-z0-9]", "", c.lower()) == key:
            return i
    return None


def read_zip_images(data: bytes, limit: int = 1500):
    """Zip of images -> list of (filename, bytes, true_class_index | None). Folder name = label."""
    out, skipped, total = [], 0, 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            n = info.filename
            if info.is_dir() or "__MACOSX" in n or n.split("/")[-1].startswith("."):
                continue
            if not n.lower().endswith(IMG_EXT):
                continue
            total += info.file_size
            if info.file_size > MAX_IMG_BYTES or total > 1.5 * 1024 ** 3:
                skipped += 1
                continue
            if len(out) >= limit:
                skipped += 1
                continue
            parts = n.split("/")
            label = _class_from_folder(parts[-2]) if len(parts) > 1 else None
            out.append((n, z.read(info), label))
    return out, skipped


def evaluate(y_true, y_pred, n: int = len(CLASSES)) -> dict:
    """Accuracy, per-class precision/recall/F1 and confusion matrix (no sklearn needed)."""
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp, sup, pred = cm.diagonal().astype(float), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(n), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(n), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    present = sup > 0
    return {"cm": cm, "support": sup, "precision": prec, "recall": rec, "f1": f1,
            "accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "macro": (float(prec[present].mean()), float(rec[present].mean()), float(f1[present].mean()))
            if present.any() else (0, 0, 0)}
