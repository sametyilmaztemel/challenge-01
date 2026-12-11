"""MAVLink v2 telemetry output: framing, pymavlink parity, rate limiting, error handling."""
import math
import socket
import struct
from types import SimpleNamespace

import pytest

from tiny_aero import mavlink_out as mo


# ---------------------------------------------------------------- helpers
class FakeClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeSock:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def sendto(self, data, addr):
        if self.fail:
            raise OSError("network down")
        self.calls.append((bytes(data), addr))
        return len(data)

    def close(self):
        pass


def parse_frame(frame):
    """Minimal independent parser: (msgid, seq, sysid, compid, payload)."""
    assert frame[0] == 0xFD
    ln, incompat, compat, seq, sysid, compid = frame[1:7]
    assert incompat == 0 and compat == 0
    msgid = frame[7] | (frame[8] << 8) | (frame[9] << 16)
    payload = frame[10:10 + ln]
    assert len(frame) == 10 + ln + 2
    crc = mo.crc_x25(bytes([mo.CRC_EXTRA[msgid]]), mo.crc_x25(frame[1:10 + ln]))
    assert struct.unpack("<H", frame[-2:])[0] == crc
    return msgid, seq, sysid, compid, payload


def msgids(sock):
    return [parse_frame(d)[0] for d, _ in sock.calls]


def result(pred="normal", conf=0.9, probs=None):
    return SimpleNamespace(t_mono=0.0, predicted=pred, confidence=conf,
                           probs=probs if probs is not None else {"normal": 0.9, "abnormal_vibration": 0.1},
                           valid=True)


def pymav():
    pytest.importorskip("pymavlink")
    from pymavlink.dialects.v20 import common
    return common


def pack_pymav(common, msg, seq, sysid, compid):
    mav = common.MAVLink(None, srcSystem=sysid, srcComponent=compid)
    mav.seq = seq
    return bytes(msg.pack(mav))


def decode_pymav(common, data):
    mav = common.MAVLink(None)
    msgs = mav.parse_buffer(data)
    assert msgs, "pymavlink did not decode the frame"
    return msgs


# ---------------------------------------------------------------- CRC / framing
def test_crc_known_vector():
    assert mo.crc_x25(b"123456789") == 0x6F91
    assert mo.crc_x25(b"") == 0xFFFF
    assert mo.crc_x25(b"56789", mo.crc_x25(b"1234")) == 0x6F91


def test_crc_extra_and_layout_match_pymavlink():
    common = pymav()
    expected = {
        mo.MSG_HEARTBEAT: (common.MAVLink_heartbeat_message,
                           ["custom_mode", "type", "autopilot", "base_mode", "system_status",
                            "mavlink_version"], mo._HEARTBEAT),
        mo.MSG_NAMED_VALUE_FLOAT: (common.MAVLink_named_value_float_message,
                                   ["time_boot_ms", "value", "name"], mo._NAMED_VALUE_FLOAT),
        mo.MSG_STATUSTEXT: (common.MAVLink_statustext_message,
                            ["severity", "text", "id", "chunk_seq"], mo._STATUSTEXT),
    }
    for msgid, (cls, order, st) in expected.items():
        assert cls.id == msgid
        assert cls.crc_extra == mo.CRC_EXTRA[msgid]
        assert list(cls.ordered_fieldnames) == order
        assert cls.unpacker.format == st.format


def test_frame_header_and_truncation():
    f = mo.encode_statustext(6, "hi", seq=7, sysid=3, compid=191)
    msgid, seq, sysid, compid, payload = parse_frame(f)
    assert (msgid, seq, sysid, compid) == (253, 7, 3, 191)
    assert payload == bytes([6]) + b"hi"  # trailing zeros (text pad, id, chunk_seq) truncated
    hb = mo.encode_heartbeat(seq=300)  # seq wraps to uint8
    assert parse_frame(hb)[1] == 300 & 0xFF
    # all-zero payload keeps one byte
    assert len(parse_frame(mo.encode_frame(0, bytes(9)))[4]) == 1


# ---------------------------------------------------------------- pymavlink parity
@pytest.mark.parametrize("status", [3, 4, 5])
def test_heartbeat_parity(status):
    common = pymav()
    ours = mo.encode_heartbeat(status, seq=42, sysid=1, compid=191)
    ref = pack_pymav(common, common.MAVLink_heartbeat_message(18, 8, 0, 0, status, 3), 42, 1, 191)
    assert ours == ref
    m = decode_pymav(common, ours)[0]
    assert m.get_type() == "HEARTBEAT"
    assert (m.type, m.autopilot, m.base_mode, m.custom_mode, m.system_status, m.mavlink_version) == \
        (18, 8, 0, 0, status, 3)
    assert (m.get_srcSystem(), m.get_srcComponent(), m.get_seq()) == (1, 191, 42)


@pytest.mark.parametrize("name,value,tb", [("TA_HLTH", 87.5, 1234), ("TA_PANOM", 0.0, 0),
                                           ("TA_STATE", 3.0, 2 ** 32 - 1), ("ABCDEFGHIJ", -1.25, 5)])
def test_named_value_float_parity(name, value, tb):
    common = pymav()
    ours = mo.encode_named_value_float(tb, name, value, seq=255, sysid=9, compid=200)
    ref = pack_pymav(common, common.MAVLink_named_value_float_message(tb, name.encode(), value),
                     255, 9, 200)
    assert ours == ref
    m = decode_pymav(common, ours)[0]
    assert m.get_type() == "NAMED_VALUE_FLOAT"
    assert m.name == name and m.time_boot_ms == tb
    assert m.value == pytest.approx(value)


@pytest.mark.parametrize("sev,text", [(4, "TinyAero: ANOMALY abnormal_vibration p=0.93"),
                                      (5, "TinyAero: NORMAL"), (3, "x" * 50)])
def test_statustext_parity(sev, text):
    common = pymav()
    ours = mo.encode_statustext(sev, text, seq=1, sysid=1, compid=191)
    ref = pack_pymav(common, common.MAVLink_statustext_message(sev, text.encode(), 0, 0), 1, 1, 191)
    assert ours == ref
    m = decode_pymav(common, ours)[0]
    assert m.get_type() == "STATUSTEXT"
    assert m.severity == sev and m.text == text and m.id == 0 and m.chunk_seq == 0


# ---------------------------------------------------------------- truncation / sanitising
def test_name_and_text_truncation_and_non_ascii():
    p = parse_frame(mo.encode_named_value_float(0, "TOO_LONG_NAME_X", 1.0))[4]
    assert p[8:18] == b"TOO_LONG_N"
    p = parse_frame(mo.encode_statustext(6, "y" * 80))[4]
    assert p[1:] == b"y" * 50
    p = parse_frame(mo.encode_statustext(6, "Durum: ağır titreşim\n"))[4]
    text = p[1:]
    text.decode("ascii")  # must be pure ASCII
    assert text == b"Durum: a??r titre?im"


def test_status_text_format():
    t = mo.MavlinkPublisher.status_text(result("abnormal_vibration", 0.934), "ANOMALY")
    assert t == "TinyAero: ANOMALY abnormal_vibration p=0.93"
    assert mo.MavlinkPublisher.status_text(result(), "NORMAL") == "TinyAero: NORMAL"
    long = mo.MavlinkPublisher.status_text(result("a_very_long_label_name_that_overflows", 0.5),
                                           "SUSPECTED_ANOMALY")
    assert len(long) <= 50 and long.isascii()
    nan = mo.MavlinkPublisher.status_text(result("abnormal_vibration", float("nan")), "ANOMALY")
    assert "nan" not in nan


def test_values_skip_missing_and_non_finite():
    vf = mo.MavlinkPublisher.values_from
    assert vf(result(probs={}), "WEIRD", None) == {"TA_DEV": mo.ABSENT, "TA_SEV": mo.ABSENT}
    v = vf(result(probs={"normal": float("nan")}), "NORMAL",
           {"health_index": None, "device_baseline": {"last_score": float("inf"), "threshold": 2.0},
            "severity": None})
    assert v == {"TA_STATE": 1.0, "TA_DEV": mo.ABSENT, "TA_SEV": mo.ABSENT}
    v = vf(result(probs={"normal": 0.25}), "ANOMALY",
           {"health_index": 42.0, "device_baseline": {"last_score": 3.0, "threshold": 2.0},
            "severity": {"class": "agir"}})
    assert v == {"TA_HLTH": 42.0, "TA_PANOM": 0.75, "TA_STATE": 3.0, "TA_DEV": 1.5, "TA_SEV": 2.0}
    v = vf(result(), "NORMAL", {"device_baseline": {"last_score": 1.0, "threshold": 0.0},
                                "severity": {"class": "??"}})
    assert v["TA_DEV"] == mo.ABSENT and v["TA_SEV"] == mo.ABSENT  # explicit "does not apply"
    assert all(len(n) <= 10 for n in v)


def test_send_value_skips_nan_and_overflow():
    s = FakeSock()
    pub = mo.MavlinkPublisher(sock=s, clock=FakeClock())
    assert pub.send_value("X", float("nan")) is False
    assert pub.send_value("X", None) is False
    assert pub.send_value("X", 1e300) is False  # outside float32
    assert s.calls == [] and pub.errors == 1
    assert pub.send_value("X", 2.0) is True and pub.sent == 1


# ---------------------------------------------------------------- publisher behaviour
def test_rate_limiting_and_state_change_statustext():
    clk, s = FakeClock(100.0), FakeSock()
    pub = mo.MavlinkPublisher(host="192.0.2.5", port=14551, sock=s, clock=clk, value_rate_hz=4.0)
    snap = {"health_index": 90.0}

    pub.on_window(result(), "INITIALIZING", snap)
    first = msgids(s)
    assert first[0] == 253 and first[1] == 0 and first.count(251) == 5  # HLTH, PANOM, STATE, DEV, SEV
    assert all(addr == ("192.0.2.5", 14551) for _, addr in s.calls)

    n = len(s.calls)
    clk.t += 0.1  # within both periods: nothing
    pub.on_window(result(), "INITIALIZING", snap)
    assert len(s.calls) == n

    clk.t += 0.2  # 0.3 s since values -> values again, no heartbeat, no statustext
    pub.on_window(result(), "INITIALIZING", snap)
    new = msgids(s)[n:]
    assert new and set(new) == {251}

    # state change -> exactly one STATUSTEXT, with WARNING severity and the label/p text
    n = len(s.calls)
    clk.t += 0.05
    pub.on_window(result("abnormal_vibration", 0.93, {"normal": 0.05}), "ANOMALY", snap)
    new = s.calls[n:]
    assert [parse_frame(d)[0] for d, _ in new] == [253]
    p = parse_frame(new[0][0])[4]
    assert p[0] == mo.MAV_SEVERITY_WARNING
    assert p[1:].rstrip(b"\x00") == b"TinyAero: ANOMALY abnormal_vibration p=0.93"

    # heartbeat once per second, reflecting CRITICAL in ANOMALY
    n = len(s.calls)
    clk.t += 1.0
    pub.on_window(result("abnormal_vibration", 0.93, {"normal": 0.05}), "ANOMALY", snap)
    hbs = [parse_frame(d) for d, _ in s.calls[n:] if parse_frame(d)[0] == 0]
    assert len(hbs) == 1 and hbs[0][4][7] == mo.MAV_STATE_CRITICAL

    # 20 windows over 5 s at 4 Hz value rate -> ~5 heartbeats, ~20 value batches, no statustext
    n = len(s.calls)
    for _ in range(50):
        clk.t += 0.1
        pub.on_window(result(), "ANOMALY", snap)
    ids = msgids(s)[n:]
    assert ids.count(253) == 0
    assert 4 <= ids.count(0) <= 6
    assert ids.count(251) <= 5 * (5 * 4 + 1)

    # back to NORMAL -> NOTICE; SENSOR_INVALID -> ERROR; DEGRADED -> INFO
    for state, sev in (("NORMAL", 5), ("SENSOR_INVALID", 3), ("DEGRADED", 6), ("SUSPECTED_ANOMALY", 4)):
        n = len(s.calls)
        clk.t += mo.STATUSTEXT_MIN_INTERVAL_S  # outside the flapping limit
        pub.on_window(result(), state, snap)
        st = [parse_frame(d)[4] for d, _ in s.calls[n:] if parse_frame(d)[0] == 253]
        assert len(st) == 1 and st[0][0] == sev
    assert pub.sent == len(s.calls) and pub.errors == 0


def test_sequence_numbers_increment_and_wrap():
    s = FakeSock()
    pub = mo.MavlinkPublisher(sock=s, clock=FakeClock())
    for _ in range(300):
        pub.send_heartbeat("NORMAL")
    seqs = [parse_frame(d)[1] for d, _ in s.calls]
    assert seqs[:3] == [0, 1, 2] and seqs[255] == 255 and seqs[256] == 0


def test_time_boot_ms_since_creation():
    clk = FakeClock(50.0)
    pub = mo.MavlinkPublisher(sock=FakeSock(), clock=clk)
    clk.t = 52.5
    assert pub.time_boot_ms() == 2500
    clk.t = 50.0 + 2 ** 32 / 1000.0 + 1.0
    assert pub.time_boot_ms() == 1000


def test_send_errors_counted_never_raised():
    s = FakeSock(fail=True)
    pub = mo.MavlinkPublisher(sock=s, clock=FakeClock())
    pub.on_window(result(), "NORMAL", {"health_index": 50.0})
    assert pub.sent == 0 and pub.errors >= 3
    # malformed inputs never raise either
    pub2 = mo.MavlinkPublisher(sock=FakeSock(), clock=FakeClock())
    pub2.on_window(None, "NORMAL", "not-a-dict")
    pub2.on_window(object(), None, {"device_baseline": "x", "severity": 3})
    # closed publisher counts errors
    pub2.close()
    pub2.send_heartbeat()
    assert pub2.errors >= 1


def test_real_udp_loopback_decoded_by_pymavlink():
    common = pymav()
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    port = rx.getsockname()[1]
    pub = mo.MavlinkPublisher(host="127.0.0.1", port=port, sysid=2, compid=191)
    try:
        pub.on_window(result("abnormal_vibration", 0.93, {"normal": 0.07}), "ANOMALY",
                      {"health_index": 31.0, "severity": {"class": "hafif"}})
        expected = pub.sent
        assert expected >= 6 and pub.errors == 0
        got = []
        for _ in range(expected):
            data, _ = rx.recvfrom(512)
            got.extend(decode_pymav(common, data))
    finally:
        pub.close()
        rx.close()
    types = [m.get_type() for m in got]
    assert types[0] == "STATUSTEXT" and "HEARTBEAT" in types
    vals = {m.name: m.value for m in got if m.get_type() == "NAMED_VALUE_FLOAT"}
    assert vals["TA_STATE"] == 3.0 and vals["TA_SEV"] == 1.0 and vals["TA_HLTH"] == 31.0
    assert vals["TA_PANOM"] == pytest.approx(0.93, abs=1e-6)
    hb = next(m for m in got if m.get_type() == "HEARTBEAT")
    assert hb.system_status == mo.MAV_STATE_CRITICAL and hb.get_srcSystem() == 2
    assert all(not math.isnan(v) for v in vals.values())


def test_runtime_module_does_not_import_pymavlink():
    import ast
    import inspect

    from tiny_aero import contracts

    def imports(mod):
        names = set()
        for node in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        return names

    # the shared helper module (json_safe / finite_float) is stdlib-only as well
    assert imports(mo) <= {"__future__", "math", "socket", "struct", "time", "typing", "contracts"}
    assert imports(contracts) <= {"__future__", "json", "math", "dataclasses", "pathlib", "typing"}



def test_statustext_flapping_is_coalesced_but_escalation_is_immediate():
    clk, s = FakeClock(100.0), FakeSock()
    pub = mo.MavlinkPublisher(sock=s, clock=clk, value_rate_hz=0)
    pub.on_window(result(), "NORMAL", None)
    def texts():
        return [parse_frame(d)[4][1:].rstrip(b"\x00") for d, _ in s.calls if parse_frame(d)[0] == 253]
    assert texts() == [b"TinyAero: NORMAL"]
    for i in range(20):  # 0.1 s flapping NORMAL <-> UNKNOWN for 2 s
        clk.t += 0.1
        pub.on_window(result("normal", 0.5), "UNKNOWN" if i % 2 == 0 else "NORMAL", None)
    assert len(texts()) <= 2  # at most one more within the 2 s limit
    clk.t += 0.1
    pub.on_window(result("abnormal_vibration", 0.9, {"normal": 0.1}), "ANOMALY", None)
    assert texts()[-1].startswith(b"TinyAero: ANOMALY")  # escalation bypasses the limit


def test_service_state_path_without_windows():
    clk, s = FakeClock(100.0), FakeSock()
    pub = mo.MavlinkPublisher(sock=s, clock=clk)
    pub.on_service_state("RESTARTING", "OSError: bus")
    frames = [parse_frame(d) for d, _ in s.calls]
    assert frames[0][0] == 253 and frames[0][4][0] == mo.MAV_SEVERITY_ERROR
    hb = [f for f in frames if f[0] == 0][0]
    assert hb[4][7] == mo.MAV_STATE_CRITICAL
    pub.on_service_state("STOPPED")
    assert [parse_frame(d) for d, _ in s.calls][-2][0] == 0  # final heartbeat (STANDBY) + TA_STATE


def test_hostname_resolved_once():
    s = FakeSock()
    pub = mo.MavlinkPublisher(host="localhost", port=14550, sock=s, clock=FakeClock())
    assert pub.dest[0] in ("127.0.0.1", "::1")
