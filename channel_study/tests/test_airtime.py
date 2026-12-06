"""Time on air (Eqs. (5)-(6)), the airtime constants, per-slot feasibility and the context numbers."""
import pytest

import airtime

# Table II (ms): Raw 6 B, Raw+Tok 7 B, Tok 1 B (+ 13 B overhead) at SF7, SF9, SF10, SF12
TABLE_II = {7: (51.456, 56.576, 46.336), 9: (185.344, 185.344, 164.864), 10: (329.728, 370.688, 288.768),
            12: (1318.912, 1318.912, 1155.072)}
# byte and airtime table of the accounting (frame bytes, SF, ms), including the 3 B and 8 B records
ACCOUNTING = [(19, 7, 51.456), (20, 7, 56.576), (21, 7, 56.576), (14, 7, 46.336), (16, 7, 51.456),
              (19, 9, 185.344), (20, 9, 185.344), (21, 9, 185.344), (14, 9, 164.864), (16, 9, 164.864),
              (19, 10, 329.728), (20, 10, 370.688), (21, 10, 370.688), (14, 10, 288.768), (16, 10, 329.728),
              (19, 12, 1318.912), (20, 12, 1318.912), (21, 12, 1482.752), (14, 12, 1155.072), (16, 12, 1318.912)]
UPLINK = [51.456, 102.912, 185.344, 329.728, 741.376, 1318.912]
TOKEN = [46.336, 82.432, 164.864, 288.768, 659.456, 1155.072]
ACK = [41.216, 72.192, 144.384, 288.768, 577.536, 991.232]


def test_table_ii():
    for sf, (raw, rawtok, tok) in TABLE_II.items():
        assert airtime.toa_ms(19, sf) == pytest.approx(raw, abs=1e-3)
        assert airtime.toa_ms(20, sf) == pytest.approx(rawtok, abs=1e-3)
        assert airtime.toa_ms(14, sf) == pytest.approx(tok, abs=1e-3)


def test_accounting_table():
    for L, sf, ms in ACCOUNTING:
        assert airtime.toa_ms(L, sf) == pytest.approx(ms, abs=1e-3)


def test_constants_per_sf():
    for sf, u, t, a in zip(airtime.SFS, UPLINK, TOKEN, ACK):
        assert airtime.toa_ms(19, sf) == pytest.approx(u, abs=1e-3)
        assert airtime.toa_ms(14, sf) == pytest.approx(t, abs=1e-3)
        assert airtime.toa_ms(12, sf, crc=False) == pytest.approx(a, abs=1e-3)


def test_per_slot_feasibility_ranges():
    want = {"base": 12, "rep2": 12, "chg2": 12, "sod1": 12, "tok": 12, "rep3": 11, "chg3": 11, "conf2": 11,
            "sod3": 11, "conf7": 10}
    for name, top in want.items():
        assert airtime.feasible_sfs(name) == list(range(7, top + 1)), name


def test_context_numbers():
    per_day = [round(airtime.per_day_s(1, 19, sf), 1) for sf in airtime.SFS]
    assert per_day == [14.8, 29.6, 53.4, 95.0, 213.5, 379.8]
    assert round(airtime.per_day_s(3, 19, 12), 1) == 1139.5
    t10 = airtime.toa_ms(19, 10) / 1000
    assert round(701 * t10, 1) == 231.1 and round(800 * t10, 1) == 263.8
    assert round(800 * airtime.toa_ms(19, 11) / 1000, 1) == 593.1
    assert round(300 * airtime.toa_ms(19, 12) / 1000, 1) == 395.7
    ctx = {(r["name"], r["sf"]): r["value"] for r in airtime.context_rows()}
    rx1 = "acknowledgements per day within the gateway's 1 % sub-band (RX1)"
    assert ctx[(rx1, 12)] == 871 and ctx[(rx1, 7)] == 20962
    assert airtime.DAILY_BUDGET_S == 864.0


def test_m2_rows():
    rows = {(r["name"], r["sf"]): r for r in airtime.frame_rows()}
    tree = rows[("tree download (21 B + 13 B)", 7)]
    assert tree["bytes"] == 34 and tree["crc"] == 0
    state = rows[("uplink with logged actuator state (7 B + 13 B)", 12)]
    assert state["toa_ms"] == pytest.approx(1318.912, abs=1e-3)
