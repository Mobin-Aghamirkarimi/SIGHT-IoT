"""airtime.py - LoRaWAN time on air, daily airtime and duty-cycle feasibility (Section IV-E, Eqs. (5)-(6)).

125 kHz bandwidth, coding rate 4/5, 8 preamble symbols, explicit header; low-data-rate optimisation from SF11.
Uplink frames carry a 16-bit CRC; downlinks (acknowledgements, tree download) do not, so the 16-bit CRC term is
dropped from Eq. (5) for them.  EU868: the three default uplink channels share one sub-band with a 1 % duty cycle, so
after a transmission of T_air the device is silent for 99 T_air on all three; with strictly periodic five-minute
slots a baseline that sends at most k_max frames in one slot is feasible at an SF iff k_max * 100 * T_air <= 300 s.
"""
import paths

SFS = (7, 8, 9, 10, 11, 12)
OVERHEAD = 13                      # MHDR, FHDR, FPort, MIC
FRAMES = {                         # name: (total bytes L, CRC on)
    "uplink Raw (6 B + 13 B)": (19, True),
    "token frame (1 B + 13 B)": (14, True),
    "acknowledgement (empty downlink, 12 B)": (12, False),
    "tree download (21 B + 13 B)": (34, False),
    "uplink with logged actuator state (7 B + 13 B)": (20, True),
}
UPLINK_BYTES, TOKEN_BYTES, ACK_BYTES = 19, 14, 12
SLOT_S = 300.0
DUTY = 0.01
DAILY_BUDGET_S = DUTY * 86400.0    # 864 s
RX2_DUTY = 0.10


def n_payload_symbols(L, sf, crc=True):
    de = 1 if sf >= 11 else 0
    num = 8 * L - 4 * sf + 28 + (16 if crc else 0)
    den = 4 * (sf - 2 * de)
    return 8 + 5 * max(-(-num // den), 0)


def toa_ms(L, sf, crc=True):
    """Time on air in ms of a frame of L bytes (application payload plus the 13 B of overhead), Eqs. (5)-(6)."""
    return (12.25 + n_payload_symbols(L, sf, crc)) * 2 ** sf / 125.0


def per_day_s(mean_tx_per_slot, L, sf, crc=True):
    return mean_tx_per_slot * paths.SLOTS_PER_DAY * toa_ms(L, sf, crc) / 1000.0


def slot_feasible(k_max, L, sf, crc=True):
    """Per-slot duty-cycle condition: k_max transmissions and their off-times fit in one slot."""
    return k_max * 100 * toa_ms(L, sf, crc) / 1000.0 <= SLOT_S


def feasible_sfs(name):
    """SFs at which a baseline is feasible by its fixed k_max (token frames for B-sod and mode Tok)."""
    L = TOKEN_BYTES if name in ("sod1", "sod3", "tok") else UPLINK_BYTES
    return [sf for sf in SFS if slot_feasible(paths.K_MAX[name], L, sf)]


def max_feasible_sf(name):
    f = feasible_sfs(name)
    return max(f) if f else None


def frame_rows():
    rows = []
    for name, (L, crc) in FRAMES.items():
        for sf in SFS:
            t = toa_ms(L, sf, crc)
            rows.append(dict(kind="frame", name=name, bytes=L, crc=int(crc), sf=sf, toa_ms=t,
                             per_day_one_per_slot_s=per_day_s(1, L, sf, crc),
                             share_of_daily_budget_pct=100 * per_day_s(1, L, sf, crc) / DAILY_BUDGET_S))
    return rows


def feasibility_rows():
    rows = []
    for name, k in paths.K_MAX.items():
        L = TOKEN_BYTES if name in ("sod1", "sod3", "tok") else UPLINK_BYTES
        for sf in SFS:
            t = toa_ms(L, sf)
            rows.append(dict(kind="per-slot feasibility", name=paths.LABEL[name], bytes=L, crc=1, sf=sf, toa_ms=t,
                             k_max=k, slot_span_s=k * 100 * t / 1000.0, per_slot_feasible=int(slot_feasible(k, L, sf))))
    return rows


def context_rows():
    """Context lines (no outcome): acknowledgement budget of the gateway and the largest slot spans."""
    rows = []
    for sf in SFS:
        t_ack = toa_ms(ACK_BYTES, sf, crc=False) / 1000.0
        rows.append(dict(kind="context", name="acknowledgements per day within the gateway's 1 % sub-band (RX1)", sf=sf,
                         value=int(DAILY_BUDGET_S // t_ack)))
        rows.append(dict(kind="context", name="acknowledgements per day within the 10 % RX2 sub-band", sf=sf,
                         value=int(RX2_DUTY * 86400.0 // t_ack)))
        t_up = toa_ms(UPLINK_BYTES, sf) / 1000.0
        rows.append(dict(kind="context", name="8 attempts: start of the first to end of the last transmission (s)",
                         sf=sf, value=(7 * 100 + 1) * t_up))
        rows.append(dict(kind="context", name="8 attempts: end of the last off-time (s)", sf=sf, value=8 * 100 * t_up))
        rows.append(dict(kind="context", name="3 frames in one slot: end of the last off-time (s)", sf=sf,
                         value=3 * 100 * t_up))
        rows.append(dict(kind="context", name="3 Raw frames in every slot: airtime per day (s)", sf=sf,
                         value=per_day_s(3, UPLINK_BYTES, sf)))
    return rows
