"""Optional, passive MAVLink v2 telemetry output for the Tiny-Aero health monitor.

What it is
----------
A small, standard-library-only MAVLink v2 encoder plus a UDP publisher that lets a flight
controller (ArduPilot) or a ground station (QGroundControl, Mission Planner) *see* the state of
the vibration health monitor. It is entirely optional: nothing in the runtime depends on it and
pymavlink is NOT needed at runtime (it is only used by the test-suite to prove byte-for-byte
parity with the official encoder).

Passive by design
-----------------
* Outbound UDP only, to the single configured destination (default 127.0.0.1:14550). The socket is
  never bound for receiving and nothing is ever read from the network.
* Only informational messages are emitted. No COMMAND_*, no mode/arming/mission/parameter
  messages: nothing this module sends can change vehicle behaviour.
* Send failures are counted (``MavlinkPublisher.errors``) and never raised into the caller, so a
  missing or unreachable ground station can never disturb the monitor.

Messages (common dialect, MAVLink v2 framing, unsigned)
-------------------------------------------------------
* HEARTBEAT (id 0) at 1 Hz: type MAV_TYPE_ONBOARD_CONTROLLER (18), autopilot
  MAV_AUTOPILOT_INVALID (8), base_mode 0, custom_mode 0, mavlink_version 3, system_status
  MAV_STATE_STANDBY (3) while INITIALIZING, MAV_STATE_CRITICAL (5) while ANOMALY and
  MAV_STATE_ACTIVE (4) otherwise. Default sysid 1 / compid 191 (MAV_COMP_ID_ONBOARD_COMPUTER).
* NAMED_VALUE_FLOAT (id 251), at most ``value_rate_hz`` per name:
    - ``TA_HLTH``  health index 0..100
    - ``TA_PANOM`` 1 - P(normal)
    - ``TA_STATE`` monitor state code (INITIALIZING 0, NORMAL 1, SUSPECTED_ANOMALY 2, ANOMALY 3,
      SENSOR_INVALID 4, UNKNOWN 5, DEGRADED 6)
    - ``TA_DEV``   device-baseline score / threshold (>1 means novel), when available
    - ``TA_SEV``   severity class (0 yok, 1 hafif, 2 agir), only while present
  Non-finite or missing values are simply not sent.
* STATUSTEXT (id 253) only when the monitor state changes, e.g.
  ``TinyAero: ANOMALY abnormal_vibration p=0.93`` (ASCII, <= 50 chars). Severity:
  MAV_SEVERITY_WARNING (4) entering ANOMALY / SUSPECTED_ANOMALY, MAV_SEVERITY_ERROR (3) for
  SENSOR_INVALID, MAV_SEVERITY_NOTICE (5) when back to NORMAL, MAV_SEVERITY_INFO (6) otherwise.

Viewing it
----------
* QGroundControl: listens on UDP 14550 by default, so point the publisher at the GCS host. The
  component shows up as a separate system/component; NAMED_VALUE_FLOAT values appear in
  Analyze Tools -> MAVLink Inspector (and can be added to the instrument panel / "Values"
  widget), STATUSTEXT appears in the messages/notification area.
* Mission Planner: connect UDP 14550; NAMED_VALUE_FLOAT values appear in the Flight Data
  "Quick" tab (double-click to pick the TA_* values) and in the status list, STATUSTEXT in the
  Messages tab / HUD.

Forwarding through ArduPilot
----------------------------
To merge this stream with the autopilot's own telemetry, run a MAVLink router (e.g.
mavlink-router or MAVProxy) on the companion computer that combines the flight-controller serial
link and this UDP stream, or wire the board to a flight-controller TELEM port configured for
MAVLink 2. ArduPilot then routes the messages to the GCS. Setting up that router / serial link is
out of scope for this module, which only emits UDP datagrams.
"""
from __future__ import annotations

import math
import socket
import struct
import time
from typing import Any, Callable, Dict, Optional

__all__ = [
    "MSG_HEARTBEAT", "MSG_NAMED_VALUE_FLOAT", "MSG_STATUSTEXT", "CRC_EXTRA", "STATE_CODES",
    "SEVERITY_CODES", "crc_x25", "encode_frame", "encode_heartbeat", "encode_named_value_float",
    "encode_statustext", "status_for_state", "statustext_severity", "MavlinkPublisher",
]

MAVLINK_STX_V2 = 0xFD

MSG_HEARTBEAT = 0
MSG_NAMED_VALUE_FLOAT = 251
MSG_STATUSTEXT = 253
# CRC_EXTRA verified against pymavlink.dialects.v20.common (see tests/test_mavlink.py).
CRC_EXTRA = {MSG_HEARTBEAT: 50, MSG_NAMED_VALUE_FLOAT: 170, MSG_STATUSTEXT: 83}

MAV_TYPE_ONBOARD_CONTROLLER = 18
MAV_AUTOPILOT_INVALID = 8
MAV_COMP_ID_ONBOARD_COMPUTER = 191
MAV_STATE_STANDBY = 3
MAV_STATE_ACTIVE = 4
MAV_STATE_CRITICAL = 5

MAV_SEVERITY_ERROR = 3
MAV_SEVERITY_WARNING = 4
MAV_SEVERITY_NOTICE = 5
MAV_SEVERITY_INFO = 6

STATE_CODES = {"INITIALIZING": 0, "NORMAL": 1, "SUSPECTED_ANOMALY": 2, "ANOMALY": 3,
               "SENSOR_INVALID": 4, "UNKNOWN": 5, "DEGRADED": 6,
               # service-level states (sent by the supervisor, not by the event FSM)
               "RESTARTING": 7, "STOPPED": 8}
ABSENT = -1.0  # sentinel for TA_SEV / TA_DEV when the value does not apply (GCS shows last value otherwise)
STATUSTEXT_MIN_INTERVAL_S = 2.0  # coalesce state flapping; escalations bypass the limit
_ESCALATIONS = ("ANOMALY", "SENSOR_INVALID", "RESTARTING", "STOPPED")
SEVERITY_CODES = {"yok": 0, "hafif": 1, "agir": 2}

NAME_LEN = 10
TEXT_LEN = 50
_TEXT_PREFIX = "TinyAero: "

# Payload layouts: fields sorted by type size (largest first), extensions appended in
# declaration order -- the MAVLink wire order.
_HEARTBEAT = struct.Struct("<IBBBBB")      # custom_mode, type, autopilot, base_mode, system_status, mavlink_version
_NAMED_VALUE_FLOAT = struct.Struct("<If10s")  # time_boot_ms, value, name[10]
_STATUSTEXT = struct.Struct("<B50sHB")     # severity, text[50], (ext) id, (ext) chunk_seq


def crc_x25(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/MCRF4XX (MAVLink X.25 accumulate) over ``data``, starting from ``crc``."""
    for b in data:
        tmp = (b ^ (crc & 0xFF)) & 0xFF
        tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc


def encode_frame(msgid: int, payload: bytes, seq: int = 0, sysid: int = 1,
                 compid: int = MAV_COMP_ID_ONBOARD_COMPUTER) -> bytes:
    """Wrap a full (untruncated) payload into an unsigned MAVLink v2 frame."""
    body = payload.rstrip(b"\x00") or payload[:1] or b"\x00"  # v2 trailing-zero truncation, >= 1 byte
    header = struct.pack("<BBBBBBHB", len(body), 0, 0, seq & 0xFF, sysid & 0xFF, compid & 0xFF,
                         msgid & 0xFFFF, (msgid >> 16) & 0xFF)
    crc = crc_x25(header + body)
    crc = crc_x25(bytes((CRC_EXTRA[msgid],)), crc)
    return bytes((MAVLINK_STX_V2,)) + header + body + struct.pack("<H", crc)


def _ascii(text: str, limit: int) -> bytes:
    """ASCII-only (non-ASCII -> '?'), control characters dropped, truncated to ``limit`` bytes."""
    s = "".join(ch if 32 <= ord(ch) < 127 else ("?" if ord(ch) >= 127 else "") for ch in str(text))
    return s.encode("ascii")[:limit]


def encode_heartbeat(system_status: int = MAV_STATE_ACTIVE, seq: int = 0, sysid: int = 1,
                     compid: int = MAV_COMP_ID_ONBOARD_COMPUTER,
                     mav_type: int = MAV_TYPE_ONBOARD_CONTROLLER,
                     autopilot: int = MAV_AUTOPILOT_INVALID, base_mode: int = 0,
                     custom_mode: int = 0, mavlink_version: int = 3) -> bytes:
    payload = _HEARTBEAT.pack(custom_mode & 0xFFFFFFFF, mav_type, autopilot, base_mode,
                              system_status, mavlink_version)
    return encode_frame(MSG_HEARTBEAT, payload, seq, sysid, compid)


def encode_named_value_float(time_boot_ms: int, name: str, value: float, seq: int = 0,
                             sysid: int = 1, compid: int = MAV_COMP_ID_ONBOARD_COMPUTER) -> bytes:
    """NAMED_VALUE_FLOAT; ``name`` is made ASCII and truncated to 10 bytes."""
    payload = _NAMED_VALUE_FLOAT.pack(int(time_boot_ms) & 0xFFFFFFFF, float(value),
                                      _ascii(name, NAME_LEN))
    return encode_frame(MSG_NAMED_VALUE_FLOAT, payload, seq, sysid, compid)


def encode_statustext(severity: int, text: str, seq: int = 0, sysid: int = 1,
                      compid: int = MAV_COMP_ID_ONBOARD_COMPUTER) -> bytes:
    """STATUSTEXT (single chunk: id 0, chunk_seq 0); ``text`` made ASCII, truncated to 50 bytes."""
    payload = _STATUSTEXT.pack(int(severity) & 0xFF, _ascii(text, TEXT_LEN), 0, 0)
    return encode_frame(MSG_STATUSTEXT, payload, seq, sysid, compid)


def status_for_state(fsm_state: Optional[str]) -> int:
    if fsm_state in ("INITIALIZING", "STOPPED"):
        return MAV_STATE_STANDBY
    if fsm_state in ("ANOMALY", "SENSOR_INVALID", "DEGRADED", "RESTARTING"):
        return MAV_STATE_CRITICAL
    return MAV_STATE_ACTIVE


def statustext_severity(fsm_state: str) -> int:
    if fsm_state in ("ANOMALY", "SUSPECTED_ANOMALY"):
        return MAV_SEVERITY_WARNING
    if fsm_state in ("SENSOR_INVALID", "RESTARTING"):
        return MAV_SEVERITY_ERROR
    if fsm_state == "NORMAL":
        return MAV_SEVERITY_NOTICE
    return MAV_SEVERITY_INFO


def _finite(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class MavlinkPublisher:
    """Push monitor state as MAVLink v2 over UDP. Call :meth:`on_window` once per window."""

    HEARTBEAT_PERIOD_S = 1.0

    def __init__(self, host: str = "127.0.0.1", port: int = 14550, sysid: int = 1,
                 compid: int = MAV_COMP_ID_ONBOARD_COMPUTER, value_rate_hz: float = 4.0,
                 clock: Callable[[], float] = time.monotonic, sock: Any = None):
        # resolve ONCE (a hostname in sendto() would do a blocking DNS lookup per datagram)
        fam, _, _, _, addr = socket.getaddrinfo(str(host), int(port), 0, socket.SOCK_DGRAM)[0]
        self.dest = addr
        self.sysid = int(sysid) & 0xFF
        self.compid = int(compid) & 0xFF
        self.value_period_s = 1.0 / value_rate_hz if value_rate_hz and value_rate_hz > 0 else 0.0
        self.clock = clock
        self._t0 = clock()
        self._seq = 0
        self._last_hb: Optional[float] = None
        self._last_values: Optional[float] = None
        self._last_state: Optional[str] = None  # last state announced by STATUSTEXT
        self._last_text_t: Optional[float] = None
        self._pending: Optional[tuple] = None  # (state, text) waiting for the rate limit
        self.last_error: Optional[str] = None
        self.sent = 0
        self.errors = 0
        self._own_sock = sock is None
        if sock is None:
            sock = socket.socket(fam, socket.SOCK_DGRAM)
            sock.setblocking(False)
        self.sock = sock

    # -- low level -------------------------------------------------------------------------
    def _next_seq(self) -> int:
        s = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return s

    def time_boot_ms(self) -> int:
        return int(max(self.clock() - self._t0, 0.0) * 1000.0) & 0xFFFFFFFF

    def _send(self, frame: bytes) -> bool:
        if self.sock is None:
            self.errors += 1
            return False
        try:
            self.sock.sendto(frame, self.dest)
        except Exception as exc:  # never propagate network problems into the monitor
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.sent += 1
        return True

    def send_heartbeat(self, fsm_state: Optional[str] = None) -> bool:
        return self._send(encode_heartbeat(status_for_state(fsm_state), self._next_seq(),
                                           self.sysid, self.compid))

    def send_value(self, name: str, value: Any) -> bool:
        v = _finite(value)
        if v is None:
            return False
        try:
            frame = encode_named_value_float(self.time_boot_ms(), name, v, self._next_seq(),
                                             self.sysid, self.compid)
        except (struct.error, OverflowError):  # outside float32 range
            self.errors += 1
            return False
        return self._send(frame)

    def send_statustext(self, severity: int, text: str) -> bool:
        return self._send(encode_statustext(severity, text, self._next_seq(), self.sysid,
                                            self.compid))

    # -- monitor hook ----------------------------------------------------------------------
    @staticmethod
    def values_from(result: Any, fsm_state: str,
                    snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
        """Finite NAMED_VALUE_FLOAT values for one window (missing / non-finite are skipped)."""
        out: Dict[str, float] = {}
        snap = snapshot if isinstance(snapshot, dict) else {}
        hi = _finite(snap.get("health_index"))
        if hi is not None:
            out["TA_HLTH"] = hi
        probs = getattr(result, "probs", None)
        if isinstance(probs, dict) and "normal" in probs:
            pn = _finite(probs.get("normal"))
            if pn is not None:
                out["TA_PANOM"] = 1.0 - pn
        if fsm_state in STATE_CODES:
            out["TA_STATE"] = float(STATE_CODES[fsm_state])
        out["TA_DEV"] = ABSENT
        dev = snap.get("device_baseline")
        if isinstance(dev, dict):
            score, thr = _finite(dev.get("last_score")), _finite(dev.get("threshold"))
            if score is not None and thr is not None and thr > 0:
                r = _finite(score / thr)
                if r is not None:
                    out["TA_DEV"] = r
        out["TA_SEV"] = ABSENT  # always sent: a GCS keeps the last value, so "no severity" must be explicit
        sev = snap.get("severity")
        if isinstance(sev, dict) and sev.get("class") in SEVERITY_CODES:
            out["TA_SEV"] = float(SEVERITY_CODES[sev["class"]])
        return out

    @staticmethod
    def status_text(result: Any, fsm_state: str) -> str:
        text = f"{_TEXT_PREFIX}{fsm_state}"
        if fsm_state in ("ANOMALY", "SUSPECTED_ANOMALY", "UNKNOWN"):
            label = getattr(result, "predicted", None)
            if label:
                text += f" {label}"
            conf = _finite(getattr(result, "confidence", None))
            if conf is not None:
                text += f" p={conf:.2f}"
        return _ascii(text, TEXT_LEN).decode("ascii")

    def on_window(self, result: Any, fsm_state: str,
                  snapshot: Optional[Dict[str, Any]] = None) -> None:
        """Feed one monitor window. Never raises."""
        try:
            self._on_window(result, str(fsm_state), snapshot)
        except Exception:
            self.errors += 1

    def _announce(self, state: str, text: str, now: float) -> None:
        """STATUSTEXT on state change, at most one per STATUSTEXT_MIN_INTERVAL_S; escalations go out at once,
        other changes are coalesced (only the latest pending state is sent when the limit allows)."""
        if state != self._last_state:
            self._pending = (state, text)
        if self._pending is None:
            return
        st, tx = self._pending
        if (st in _ESCALATIONS or self._last_text_t is None
                or now - self._last_text_t >= STATUSTEXT_MIN_INTERVAL_S):
            self._pending = None
            if st != self._last_state:
                self._last_state = st
                self._last_text_t = now
                self.send_statustext(statustext_severity(st), tx)

    def on_service_state(self, state: str, detail: str = "") -> None:
        """Supervisor path (no windows flowing): RESTARTING / STOPPED announcements and heartbeats. Never raises."""
        try:
            now = self.clock()
            text = _ascii(f"{_TEXT_PREFIX}{state} {detail}".strip(), TEXT_LEN).decode("ascii")
            self._announce(state, text, now)
            if self._last_hb is None or now - self._last_hb >= self.HEARTBEAT_PERIOD_S or state == "STOPPED":
                self._last_hb = now
                self.send_heartbeat(state)
                self.send_value("TA_STATE", float(STATE_CODES.get(state, -1)))
        except Exception:
            self.errors += 1

    def _on_window(self, result: Any, fsm_state: str, snapshot: Optional[Dict[str, Any]]) -> None:
        now = self.clock()
        self._announce(fsm_state, self.status_text(result, fsm_state), now)
        if self._last_hb is None or now - self._last_hb >= self.HEARTBEAT_PERIOD_S:
            self._last_hb = now
            self.send_heartbeat(fsm_state)
        if self._last_values is None or now - self._last_values >= self.value_period_s:
            self._last_values = now
            for name, value in self.values_from(result, fsm_state, snapshot).items():
                self.send_value(name, value)

    def close(self) -> None:
        if self._own_sock and self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = None

    def __enter__(self) -> "MavlinkPublisher":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
