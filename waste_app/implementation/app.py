"""
Intelligent Waste Classification and Bin-Filling Analysis
Capstone Review 2 - ITA0521 Computer Vision - SIMATS Engineering

Run locally :  streamlit run app.py
Deploy      :  push this folder to GitHub -> share.streamlit.io -> main file = app.py
"""
from __future__ import annotations

import hashlib
import html as _html
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import styles
import waste_core as wc
from waste_core import CLASSES, GROUP, METRICS, group_css

st.set_page_config(page_title="Intelligent Waste Classification and Bin-Filling Analysis",
                   page_icon="♻️", layout="wide", initial_sidebar_state="collapsed")
ss = st.session_state

SIM, MAN, CSV, MQ, HTTP = ("Simulation", "Manual entry", "Dataset (CSV)",
                           "Live sensors · MQTT", "Live sensors · HTTP API")
SOURCES = [SIM, MAN, CSV, MQ, HTTP]
SAMPLE_CSV = Path(__file__).parent / "sample_data" / "bin_sensor_readings.csv"
DEFAULT_BINS = "Academic Block A, Canteen, Library, Hostel Block"


# =============================================================================== state
def init_state():
    # Always ensure every required key exists, even if "mon" was already in session state
    if "mon" not in ss:
        mon = wc.Monitor(H=40, window=5, th=80)
        mon.seed_demo()
        ss.mon = mon

    defaults = {
        "dark": False, "live": False, "source": SIM, "th": 80, "Hcm": 40, "window": 5, "interval": 2,
        "last_tick": None, "clog": [], "counts": {c: 0 for c in CLASSES}, "n_logged": 0, "img_ids": {}, "img_seq": 0,
        "logged": set(), "batch": None, "alerted": set(), "last_cls": None,
        "csv_rows": None, "csv_name": None, "csv_bad": 0, "csv_pos": 0, "csv_speed": 4, "csv_loop": True,
        "mq_host": "broker.hivemq.com", "mq_port": 1883, "mq_topic": "capstone/wastebin", "mq_tls": False,
        "mq_user": "", "mq_pass": "", "mq_seq": 0, "http_url": "", "http_token": "", "http_every": 15,
        "http_names": DEFAULT_BINS, "http_last_token": None, "http_last_poll": 0.0, "http_err": None,
        "sensor_note": None, "man_d": 20.0, "dirty": False,
    }
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v


init_state()
mon: wc.Monitor = ss.mon


# =============================================================================== cached resources
@st.cache_resource(show_spinner="Loading the trained MobileNetV2 classifier…")
def get_session():
    return wc.load_session()


@st.cache_resource(show_spinner=False)
def get_feed(host, port, topic, user, pw, tls):
    return wc.MQTTFeed(host, port, topic, user, pw, tls)


@st.cache_data(show_spinner=False, max_entries=48)
def classify_bytes(data: bytes) -> dict:
    im, err = wc.load_image(data)
    if err:
        return {"error": err}
    return {"probs": wc.predict(get_session(), [im])[0].tolist()}


# =============================================================================== small helpers
def h(s: str) -> str:
    """Strip indentation / blank lines so the HTML is never treated as markdown code."""
    return "\n".join(x.strip() for x in s.strip().splitlines() if x.strip())


def esc(x) -> str:
    return _html.escape(str(x))


def note(msg: str) -> str:
    return f'<div class="note">{msg}</div>'


def fmt_t(t) -> str:
    if t is None:
        return "–"
    return t.strftime("%H:%M:%S") if t.date() == wc.now().date() else t.strftime("%d %b %H:%M")


def show_plot(fig, key):
    try:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def show_image(im, caption=None):
    try:
        st.image(im, caption=caption, width="stretch")
    except TypeError:
        st.image(im, caption=caption, use_container_width=True)


def style_fig(fig, height=300):
    p = styles.palette(ss.dark)
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=p["ink"], family="Source Sans 3, sans-serif"),
                      legend=dict(orientation="h", y=-0.2))
    grid = "rgba(255,255,255,.12)" if ss.dark else "rgba(15,36,34,.10)"
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid)
    return fig


def table(headers, rows, empty="Nothing yet.") -> str:
    head = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) or \
        f'<tr><td colspan="{len(headers)}" class="mute">{esc(empty)}</td></tr>'
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def live_interval():
    """Auto-refresh period for the live fragments (None = no auto-refresh)."""
    return ss.interval if (ss.live and ss.source != MAN) else None


# =============================================================================== callbacks
def mark_dirty():
    """A dashboard action happened. Widgets inside the live fragment only re-run that fragment, so the
    fragment asks for one full-page re-run (refreshes the Reports tab and the auto-refresh timer)."""
    ss.dirty = True


def on_source_change():
    mark_dirty()
    ss.live, ss.last_tick, ss.sensor_note, ss.http_err = False, None, None, None
    ss.csv_pos, ss.mq_seq, ss.http_last_token = 0, 0, None
    mon.reset()
    if ss.source in (SIM, MAN):
        mon.seed_demo()
    ss.alerted = {b.name for b in mon.over_threshold()}


def toggle_live():
    mark_dirty()
    if not ss.live:
        if ss.source == CSV and not ss.csv_rows:
            ss.sensor_note = "Upload a sensor CSV (or use the bundled sample) first."
            return
        if ss.source == HTTP and not ss.http_url.strip():
            ss.sensor_note = "Enter the endpoint URL first."
            return
    ss.sensor_note = None
    ss.live, ss.last_tick = (not ss.live), None


def cb_add_waste():
    mark_dirty()
    # Store which bin to add to in session state so the live fragment can show a selector
    if mon.bins:
        ss.add_waste_target = ss.get("add_waste_target", mon.bins[0].name)
        ss.add_waste_amount = ss.get("add_waste_amount", 6.0)  # default 6 cm
    else:
        ss.add_waste_target = None
        ss.add_waste_amount = 6.0
    # After marking dirty, rerun so the live fragment can show the bin selector
    st.rerun()


def cb_collect():
    mark_dirty()
    if ss.get("collect_sel"):
        mon.collect(ss.collect_sel)
        ss.alerted.discard(ss.collect_sel)


def cb_submit_manual():
    mark_dirty()
    name = ss.get("man_new", "").strip() if str(ss.get("man_bin", "")).startswith("➕") else ss.get("man_bin")
    if not name:
        ss.sensor_note = "Enter a bin name."
        return
    ss.sensor_note = None if mon.add_reading(name, ss.man_d) is not None else "Distance must be above 0 cm."


def load_csv_df(df: pd.DataFrame, name: str):
    recs, bad = wc.parse_csv_records(df)
    mon.reset()
    ss.csv_rows, ss.csv_name, ss.csv_bad, ss.csv_pos = recs, name, bad, 0
    ss.sensor_note = None if recs else "No distance column found. Use a column named distance_cm."


def cb_use_sample():
    mark_dirty()
    load_csv_df(pd.read_csv(SAMPLE_CSV), "sample_data/bin_sensor_readings.csv")


def cb_csv_all():
    mark_dirty()
    rows = ss.csv_rows or []
    for r in rows[ss.csv_pos:]:
        mon.add_reading(r["bin"], r["d"], r["H"], r["t"])
    ss.csv_pos, ss.live = len(rows), False      # whole dataset shown; stop the replay


def cb_csv_restart():
    mark_dirty()
    mon.reset()
    ss.csv_pos = 0


def cb_publish_test():
    feed = get_feed(ss.mq_host, int(ss.mq_port), ss.mq_topic, ss.mq_user, ss.mq_pass, ss.mq_tls)
    feed.publish_test(ss.get("mq_test_bin", "Test bin"), ss.get("mq_test_d", 10.0), ss.Hcm)
    ss.sensor_note = "Test reading published - it will arrive back through the subscription."


def cb_log_item(k, p, g, img_hash):
    b = mon.find(ss.get("lb") or "")
    if b is None or img_hash in ss.logged:
        return
    ss.counts[k] += 1
    b.items += 1
    ss.n_logged += 1
    ss.logged.add(img_hash)
    ss.clog.insert(0, {"t": wc.now(), "id": ss.img_ids.get(img_hash, "–"), "k": k, "p": p, "g": g, "bin": b.name})
    del ss.clog[1000:]


def cb_log_batch():
    b = mon.find(ss.get("bl_bin") or "")
    if b is None or not ss.batch:
        return
    for r in ss.batch["rows"]:
        ss.counts[r["pred"]] += 1
        ss.clog.insert(0, {"t": wc.now(), "id": r["id"], "k": r["pred"], "p": r["conf"], "g": r["group"], "bin": b.name})
    b.items += len(ss.batch["rows"])
    ss.n_logged += len(ss.batch["rows"])
    del ss.clog[1000:]
    ss.batch["logged_to"] = b.name


# =============================================================================== live ingestion
def maybe_tick():
    """Pull new data from the active source. Time-gated so user clicks never cause extra ticks."""
    if not ss.live or ss.source == MAN:
        return
    gap = max(ss.interval, ss.http_every) if ss.source == HTTP else ss.interval
    if ss.last_tick is not None and time.time() - ss.last_tick < gap * 0.85:
        return
    ss.last_tick = time.time()
    src = ss.source
    if src == SIM:
        mon.sim_tick()
    elif src == CSV:
        rows = ss.csv_rows or []
        for r in rows[ss.csv_pos:ss.csv_pos + ss.csv_speed]:
            mon.add_reading(r["bin"], r["d"], r["H"], r["t"])
        ss.csv_pos += ss.csv_speed
        if ss.csv_pos >= len(rows):
            if ss.csv_loop:
                ss.csv_pos = 0                  # keep replaying; bins keep their history
            else:
                ss.csv_pos, ss.live = len(rows), False
    elif src == MQ:
        feed = get_feed(ss.mq_host, int(ss.mq_port), ss.mq_topic, ss.mq_user, ss.mq_pass, ss.mq_tls)
        new, ss.mq_seq = feed.since(ss.mq_seq)
        for r in new:
            mon.add_reading(r["bin"], r["d"], r["H"], r["t"])
    elif src == HTTP:
        try:
            data = wc.fetch_http(ss.http_url.strip(), ss.http_token)
            names = [x.strip() for x in ss.http_names.split(",") if x.strip()]
            recs, token = wc.parse_http_json(data, names)
            if token is None or token != ss.http_last_token:
                for r in recs:
                    mon.add_reading(r["bin"], r["d"], r["H"], r["t"])
            ss.http_last_token, ss.http_err = token, None
        except Exception as e:  # network / JSON problems must never crash the dashboard
            ss.http_err = f"{type(e).__name__}: {e}"[:200]


def toast_new_alerts():
    over = {b.name: mon.pct(b) for b in mon.over_threshold()}
    for name in set(over) - ss.alerted:
        st.toast(f"{name} is {over[name]:.0f}% full. Schedule collection.", icon="🚨")
    ss.alerted = set(over)


# =============================================================================== HTML builders
def kpis_html() -> str:
    ps = [p for p in (mon.pct(b) for b in mon.bins) if p is not None]
    avg = f"{sum(ps) / len(ps):.0f}%" if ps else "–"
    items = [("Bins monitored", len(mon.bins)), ("Bins over threshold", len(mon.over_threshold())),
             ("Average fill", avg), ("Items classified", ss.n_logged)]
    return '<div class="grid g3" style="margin-bottom:16px">' + "".join(
        f'<div class="glass kpi"><div class="mute">{k}</div><div class="big">{v}</div></div>' for k, v in items) + "</div>"


def bins_html() -> str:
    if not mon.bins:
        return '<div class="glass card"><h3>No bins yet</h3><p class="mute">Waiting for the first sensor reading. ' \
               'Bins appear automatically as soon as a reading with a new bin name arrives.</p></div>'
    cards = []
    dark = ss.dark
    for b in mon.bins:
        p = mon.pct(b)
        s = mon.status(p)
        c1, c2 = styles.TANK[s]
        pv = 0 if p is None else p
        d = mon.cur_d(b)
        cards.append(
            f'<div class="glass card bin"><div class="tank" role="img" aria-label="{esc(b.name)} {pv:.0f} percent full">'
            f'<div class="lvl" style="height:{pv:.1f}%;--c1:{c1};--c2:{c2}"></div><i style="bottom:{mon.th}%"></i></div>'
            f'<div><h3>{esc(b.name)}</h3><div class="big">{"–" if p is None else f"{p:.0f}%"}</div>'
            f'<div class="mute">D = {"–" if d is None else f"{d:.1f}"} cm · H = {b.H:g} cm · {b.items} items logged</div>'
            f'<div class="mute">updated {fmt_t(b.last_seen)}</div>'
            f'<span class="pill {s}">{mon.label(s)}</span></div></div>')
    return '<div class="grid g4">' + "".join(cards) + "</div>"


def alerts_html() -> str:
    over = mon.over_threshold()
    if not over:
        return f'<ul class="al"><li class="mute">No bins above {mon.th:g}%. Nothing to collect right now.</li></ul>'
    return '<ul class="al">' + "".join(
        f'<li><span class="dot"></span><b>{esc(b.name)}</b> is {mon.pct(b):.0f}% full (threshold {mon.th:g}%). '
        f'Schedule collection.</li>' for b in over) + "</ul>"


def status_html() -> str:
    live = ss.live and ss.source != MAN
    chips = [f'<span class="st"><span class="live-dot{"" if live else " off"}"></span>'
             f'{"LIVE" if live else "PAUSED" if ss.source != MAN else "MANUAL"}</span>',
             f'<span class="st">{esc(ss.source)}</span>',
             f'<span class="st">Last reading {fmt_t(mon.last_reading_at)}</span>',
             f'<span class="st">{mon.n_readings} readings</span>']
    if mon.n_ignored:
        chips.append(f'<span class="st" title="Invalid values such as 0 cm (no echo) are ignored">{mon.n_ignored} ignored</span>')
    if ss.source == MQ:
        try:
            feed = get_feed(ss.mq_host, int(ss.mq_port), ss.mq_topic, ss.mq_user, ss.mq_pass, ss.mq_tls)
            chips.append(f'<span class="st">Broker: {"connected" if feed.connected else esc(feed.error or "connecting…")}</span>')
        except Exception as e:
            chips.append(f'<span class="st">MQTT error: {esc(str(e)[:80])}</span>')
    if ss.source == HTTP and ss.http_err:
        chips.append(f'<span class="st">{esc(ss.http_err)}</span>')
    return "".join(chips)


def pipeline_html() -> str:
    live_recent = mon.last_reading_at and (wc.now() - mon.last_reading_at).total_seconds() < max(6, ss.interval * 3)
    over = len(mon.over_threshold())
    last = ss.last_cls
    stages = [("Image acquisition", f"{ss.img_seq} image(s) accepted", ""),
              ("Pre-processing", "224×224 · pixels → [−1, 1]", ""),
              ("CNN classification", f"Last: {esc(last)}" if last else "MobileNetV2 · 9 classes", ""),
              ("Bin-fill monitoring", f"{mon.n_readings} readings · ultrasonic D", " on" if live_recent else ""),
              ("Dashboard & alerts", f"{over} bin(s) over {mon.th:g}%", " alert" if over else "")]
    return '<div class="pipe">' + "".join(
        f'<div class="stage{c}"><b><span class="n">{i}</span>{t}</b><small>{s}</small></div>'
        for i, (t, s, c) in enumerate(stages, 1)) + "</div>"


def feed_html(n=8) -> str:
    rows = [(fmt_t(r["t"]), esc(r["bin"]), f'{r["d"]:.1f}', f'{r["fill"]:.0f}',
             f'<span class="pill {r["status"]}">{mon.label(r["status"])}</span>') for r in mon.rlog[:n]]
    return table(["Time", "Bin", "D (cm)", "Fill %", "Status"], rows, "No readings yet. Start the live feed above.")


# =============================================================================== DASHBOARD
def dashboard():
    if ss.dirty:
        ss.dirty = False
        st.rerun()                      # full-app rerun (default scope)
    # Initialize Monitor attributes from session state (safely)
    mon.th = mon.th if hasattr(mon, 'th') else ss.th
    mon.window = mon.window if hasattr(mon, 'window') else ss.window
    if mon.H != ss.Hcm:
        mon.set_height(ss.Hcm)
    maybe_tick()
    toast_new_alerts()

    st.html(h(kpis_html()))

    c1, c2, c3 = st.columns([5, 2, 2], vertical_alignment="bottom")
    with c1:
        st.html(h(f"""<div class="bar"><h2>Live bin levels</h2>
        <div class="mute">Fill % = ((H − D) / H) × 100. {"Readings are simulated until the ESP32 is connected." if ss.source == SIM else "Source: " + esc(ss.source) + "."}</div></div>"""))
    with c2:
        if ss.source == MAN:
            st.button("Manual mode", disabled=True, key="live_btn_off")
        else:
            st.button("■ Stop live" if ss.live else "▶ Start live", type="primary", key="live_btn",
                      on_click=toggle_live, help="Auto-refreshes the dashboard in real time")
    with c3:
        st.button("Add waste to a bin", key="add_btn", on_click=cb_add_waste,
                  disabled=ss.source not in (SIM, MAN) or not mon.bins,
                  help="Drops waste into a selected bin")
        # After button click, show selectors for bin and amount
        if ss.get("add_waste_target") and ss.source in (SIM, MAN):
            # Bin selector
            sel = st.selectbox("Select bin", [b.name for b in mon.bins],
                              key="add_waste_sel",
                              index=[b.name for b in mon.bins].index(ss.add_waste_target) if ss.add_waste_target in [b.name for b in mon.bins] else 0)
            # Amount selector
            amt = st.number_input("Waste amount (cm)", min_value=0.5, max_value=50.0, value=float(ss.add_waste_amount), step=0.5, key="add_waste_amt")
            # Confirm button
            if st.button("Confirm", key="confirm_add_waste"):
                mon.add_waste(ss.add_waste_target, ss.add_waste_amt)
                ss.add_waste_target = mon.bins[0].name if mon.bins else None
                ss.pop("add_waste_sel", None)
                st.rerun()

    # ---- settings
    with st.container(key="card_settings"):
        a, b, c, d = st.columns([3, 1.3, 2, 2])
        a.slider("Alert threshold (%)", 40, 95, key="th", on_change=mark_dirty)
        b.number_input("Bin height H (cm)", 10, 400, key="Hcm", step=1, on_change=mark_dirty)
        c.slider("Smoothing (last N samples)", 1, 10, key="window", on_change=mark_dirty)
        d.slider("Refresh every (s)", 1, 10, key="interval", on_change=mark_dirty)
        st.html(h(f'<span class="mute">Bin height H = {ss.Hcm:g} cm · readings smoothed over the last {ss.window} samples · '
                  f'dashed line on each tank = {ss.th}% alert threshold</span>'))

    source_panel()
    if ss.sensor_note:
        st.html(h(note(esc(ss.sensor_note))))

    st.html(h('<div style="margin:10px 0 0">' + status_html() + "</div>"))
    st.html(h('<div class="glass card" style="margin:8px 0 16px"><h3>System pipeline · live</h3>' + pipeline_html() + "</div>"))
    st.html(h(bins_html()))

    left, right = st.columns(2)
    with left, st.container(key="card_alerts"):
        st.html(h("<h3>Alerts</h3>" + alerts_html()))
        if mon.bins:
            x, y = st.columns([3, 2], vertical_alignment="bottom")
            x.selectbox("Mark a bin as collected", [b.name for b in mon.bins], key="collect_sel")
            y.button("Mark collected", key="collect_btn", on_click=cb_collect)
    with right, st.container(key="card_calc"):
        st.html(h('<h3>Fill calculator</h3><p class="mute">Worked example from Review 1: H = 40 cm, D = 8 cm gives 80%.</p>'))
        x, y = st.columns(2)
        H = x.number_input("H (cm)", min_value=0.0, value=40.0, step=1.0, key="calc_H")
        D = y.number_input("D (cm)", min_value=0.0, value=8.0, step=0.5, key="calc_D")
        if H > 0 and D >= 0:
            st.html(h(f'<div class="big">{wc.fill_pct(H, D):.0f}%</div><div class="mute">Filled height {max(0, H - D):.1f} cm</div>'))
        else:
            st.html(h('<div class="big">–</div><div class="mute">Enter H above 0 and D of 0 or more.</div>'))

    with st.container(key="card_feed"):
        st.html(h('<h3>Live sensor feed</h3><div class="scroll">' + feed_html() + "</div>"))


def source_panel():
    with st.container(key="card_source"):
        st.html(h('<h3>Data source</h3><div class="mute">Choose how readings reach the dashboard: simulated, typed in, '
                  'replayed from a dataset, or streamed from real ESP32 ultrasonic sensors.</div>'))
        st.radio("Data source", SOURCES, key="source", horizontal=True, on_change=on_source_change,
                 label_visibility="collapsed")
        src = ss.source

        if src == SIM:
            st.html(h(note(f"Generates ultrasonic-style readings every {ss.interval} s for the 4 demo bins "
                           "(same behaviour as the original prototype). Press <b>Start live</b>.")))

        elif src == MAN:
            c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
            names = [b.name for b in mon.bins] + ["➕ New bin…"]
            sel = c1.selectbox("Bin", names, key="man_bin")
            if sel.startswith("➕"):
                c1.text_input("New bin name", key="man_new")
            c2.number_input("Distance D (cm)", min_value=0.1, max_value=400.0, step=0.5, key="man_d")
            c3.button("Submit reading", type="primary", key="man_btn", on_click=cb_submit_manual)

        elif src == CSV:
            up = st.file_uploader("Sensor dataset (CSV)", type=["csv"], key="csv_up",
                                  help="Needs a distance column (distance_cm). Optional: bin, height_cm, timestamp.")
            if up is not None:
                fid = getattr(up, "file_id", f"{up.name}-{up.size}")
                if ss.get("csv_fid") != fid:
                    try:
                        load_csv_df(pd.read_csv(up), up.name)
                    except Exception as e:
                        ss.csv_rows, ss.sensor_note = None, f"Could not read the CSV: {e}"
                    ss.csv_fid = fid
                    st.rerun()
            c1, c2 = st.columns(2)
            c1.button("Use the bundled sample dataset", key="csv_sample", on_click=cb_use_sample)
            c2.download_button("Download sample CSV", SAMPLE_CSV.read_bytes(), "bin_sensor_readings.csv", "text/csv",
                               key="csv_dl")
            rows = ss.csv_rows
            if rows:
                total = len(rows)
                st.html(h(note(f"<b>{esc(ss.csv_name)}</b> · {total} valid rows · {ss.csv_bad} unreadable rows skipped. "
                               "Readings of 0 cm (no echo) are ignored during replay.")))
                x, y, z, w = st.columns([2, 1, 1.4, 1.4], vertical_alignment="bottom")
                x.slider("Rows replayed per refresh", 1, 20, key="csv_speed")
                y.checkbox("Loop", key="csv_loop")
                z.button("Load all rows now", key="csv_all", on_click=cb_csv_all)
                w.button("Restart replay", key="csv_restart", on_click=cb_csv_restart)
                st.progress(min(1.0, ss.csv_pos / total), text=f"Replayed {min(ss.csv_pos, total)} of {total} rows")

        elif src == MQ:
            c1, c2, c3, c4 = st.columns([3, 1, 3, 1], vertical_alignment="bottom")
            c1.text_input("MQTT broker host", key="mq_host")
            c2.number_input("Port", 1, 65535, key="mq_port")
            c3.text_input("Base topic", key="mq_topic", help="Sensors publish to <base>/<bin name>")
            c4.checkbox("TLS", key="mq_tls")
            with st.expander("Credentials (optional) and ESP32 payload format"):
                u, p = st.columns(2)
                u.text_input("Username", key="mq_user")
                p.text_input("Password", key="mq_pass", type="password")
                st.markdown(
                    f"Each ESP32 publishes to `{ss.mq_topic}/<bin name>` either a bare number (distance in cm) or JSON:\n\n"
                    '`{"bin":"Canteen","distance_cm":12.3,"height_cm":40}`\n\n'
                    "Bins appear automatically. The ready-made sketch is in `esp32/bin_sensor_mqtt.ino`.")
            t1, t2, t3 = st.columns([2, 1, 1], vertical_alignment="bottom")
            t1.text_input("Test bin name", "Test bin", key="mq_test_bin")
            t2.number_input("Test D (cm)", 1.0, 400.0, 10.0, key="mq_test_d")
            t3.button("Publish test reading", key="mq_test_btn", on_click=cb_publish_test,
                      help="Sends a reading to your broker so you can verify the live path without hardware")
            st.html(h(note("Press <b>Start live</b> to connect and subscribe. Public brokers (e.g. broker.hivemq.com) "
                           "are open to everyone, so use a unique base topic.")))

        elif src == HTTP:
            st.text_input("JSON endpoint URL", key="http_url",
                          placeholder="https://api.thingspeak.com/channels/<id>/feeds/last.json?api_key=…")
            a, b, c = st.columns([2, 2, 1])
            a.text_input("Bearer token (optional)", key="http_token", type="password")
            b.text_input("Bin names for field1, field2, … (ThingSpeak)", key="http_names")
            c.number_input("Poll every (s)", 2, 3600, key="http_every")
            st.html(h(note("Accepts <code>{\"bin\":…, \"distance_cm\":…}</code>, a list of those, or a ThingSpeak feed "
                           "(<code>field1</code>, <code>field2</code> … mapped to the bin names). "
                           "Press <b>Start live</b> to begin polling.")))


# =============================================================================== CLASSIFY
def result_html(probs, img_id) -> str:
    order = np.argsort(probs)[::-1]
    top = int(order[0])
    k, p = CLASSES[top], float(probs[top])
    g = GROUP[k]
    rows = "".join(f'<div class="row"><span>{CLASSES[i]}</span><div class="pb"><b style="width:{probs[i] * 100:.0f}%"></b></div>'
                   f'<span>{probs[i] * 100:.0f}%</span></div>' for i in order[:4])
    low = note("Low confidence. Retake the photo with one item, good light and a plain background.") if p < 0.6 else ""
    return (f'<h3>Result</h3><div class="mute">Image ID {esc(img_id)}</div><div class="ringw">'
            f'<div class="ring" style="--p:{p * 100:.0f}"><span>{p * 100:.0f}%</span></div>'
            f'<div><div class="big">{esc(k)}</div><span class="pill {group_css(g)}">{esc(g)}</span></div></div>{low}{rows}')


def classify_single():
    left, right = st.columns(2)
    with left, st.container(key="card_upload"):
        up = st.file_uploader("Choose or drop an image", type=["jpg", "jpeg", "png", "webp", "bmp"], key="cls_up",
                              help="JPG or PNG, one item in frame, up to 10 MB")
        with st.expander("or take a photo with your camera"):
            cam = st.camera_input("Camera", key="cls_cam", label_visibility="collapsed")
        f = cam or up
    with right, st.container(key="card_result"):
        if f is None:
            st.html(h('<h3>Result</h3><p class="mute">Upload an image to see the predicted class, confidence and disposal group.</p>'))
            return
        data = f.getvalue()
        ih = hashlib.md5(data).hexdigest()
        res = classify_bytes(data)
        if "error" in res:
            st.html(h(f'<h3>Result</h3><p class="mute">{esc(res["error"])}</p>'))
            return
        if ih not in ss.img_ids:
            ss.img_seq += 1
            ss.img_ids[ih] = f"IMG-{ss.img_seq:04d}"
        probs = np.array(res["probs"])
        top = int(probs.argmax())
        ss.last_cls = f"{CLASSES[top]} {probs[top] * 100:.0f}%"
        st.html(h(result_html(probs, ss.img_ids[ih])))
        if mon.bins:
            x, y = st.columns([3, 2], vertical_alignment="bottom")
            x.selectbox("Bin to log into", [b.name for b in mon.bins], key="lb")
            done = ih in ss.logged
            y.button("Logged ✓" if done else "Log to bin", key=f"log_{ih}", type="primary", disabled=done,
                     on_click=cb_log_item, args=(CLASSES[top], float(probs[top]), GROUP[CLASSES[top]], ih))
        st.html(h(note("Material recognition is not recycling eligibility. Local disposal rules decide the final group.")))
    with left:
        im, _ = wc.load_image(data)
        if im is not None:
            im.thumbnail((720, 720))
            show_image(im)


def run_batch(items):
    sess = get_session()
    prog = st.progress(0.0, text="Preparing images…")
    ims, meta, skipped = [], [], 0
    for i, (name, data, label) in enumerate(items):
        im, err = wc.load_image(data)
        if err:
            skipped += 1
        else:
            ims.append(im); meta.append((name, label))
        if i % 25 == 0:
            prog.progress(0.25 * (i + 1) / len(items), text=f"Decoding images… {i + 1}/{len(items)}")
    probs = []
    for i in range(0, len(ims), 32):
        probs.append(wc.predict(sess, ims[i:i + 32]))
        prog.progress(0.25 + 0.75 * min(1, (i + 32) / max(1, len(ims))), text=f"Classifying… {min(i + 32, len(ims))}/{len(ims)}")
    probs = np.concatenate(probs) if probs else np.zeros((0, len(CLASSES)))
    rows = []
    for (name, label), p in zip(meta, probs):
        k = int(p.argmax())
        ss.img_seq += 1
        rows.append({"id": f"IMG-{ss.img_seq:04d}", "file": name, "pred": CLASSES[k], "conf": float(p[k]),
                     "group": GROUP[CLASSES[k]], "true": CLASSES[label] if label is not None else None,
                     "pred_i": k, "true_i": label})
    labelled = [r for r in rows if r["true_i"] is not None]
    ev = wc.evaluate([r["true_i"] for r in labelled], [r["pred_i"] for r in labelled]) if labelled else None
    ss.batch = {"rows": rows, "skipped": skipped, "eval": ev, "n_labelled": len(labelled), "logged_to": None}
    if rows:
        ss.last_cls = f"batch of {len(rows)}"
    prog.empty()


def classify_batch():
    with st.container(key="card_batch"):
        st.html(h('<h3>Classify a dataset</h3><div class="mute">Upload several images, or a <b>.zip</b>. If the zip has one folder '
                  'per class (e.g. <code>Glass/</code>, <code>Metal/</code> as in RealWaste) the app also reports accuracy, '
                  'precision, recall and a confusion matrix.</div>'))
        files = st.file_uploader("Images or dataset zip", type=["jpg", "jpeg", "png", "webp", "bmp", "zip"],
                                 accept_multiple_files=True, key="batch_up")
        items, skipped = [], 0
        for f in files or []:
            if f.name.lower().endswith(".zip"):
                try:
                    it, sk = wc.read_zip_images(f.getvalue())
                    items += it; skipped += sk
                except Exception:
                    skipped += 1
            else:
                items.append((f.name, f.getvalue(), None))
        if items:
            nl = sum(1 for i in items if i[2] is not None)
            st.html(h(note(f"{len(items)} image(s) ready ({nl} with a class label from the folder name). "
                           "A CPU classifies roughly 20–40 images per second.")))
            if st.button(f"Classify {len(items)} image(s)", type="primary", key="batch_go"):
                run_batch(items[:1500])
        elif files is not None and not files:
            ss.batch = None
    bt = ss.batch
    if not bt:
        return
    rows, ev = bt["rows"], bt["eval"]
    n = len(rows)
    avg = sum(r["conf"] for r in rows) / n if n else 0
    low = sum(1 for r in rows if r["conf"] < 0.6)
    kp = [("Images classified", n), ("Skipped / invalid", bt["skipped"]), ("Average confidence", f"{avg * 100:.0f}%"),
          ("Low confidence (<60%)", low)]
    if ev:
        kp.append(("Accuracy on labelled images", f'{ev["accuracy"] * 100:.1f}%'))
    st.html(h('<div class="grid g3" style="margin:12px 0">' + "".join(
        f'<div class="glass kpi"><div class="mute">{k}</div><div class="big">{v}</div></div>' for k, v in kp) + "</div>"))
    cnt = pd.Series([r["pred"] for r in rows]).value_counts()
    c1, c2 = st.columns(2)
    with c1, st.container(key="card_bdist"):
        mx = max(1, cnt.max() if len(cnt) else 1)
        st.html(h("<h3>Predicted categories</h3>" + "".join(
            f'<div class="row"><span>{c}</span><div class="pb"><b style="width:{cnt.get(c, 0) / mx * 100:.0f}%"></b></div>'
            f'<span>{cnt.get(c, 0)}</span></div>' for c in CLASSES)))
        st.selectbox("Add this batch to the reports, under bin", [b.name for b in mon.bins], key="bl_bin")
        st.button("Log all to bin", key="bl_btn", on_click=cb_log_batch,
                  disabled=bt["logged_to"] is not None)
        if bt["logged_to"]:
            st.html(h(note(f"Logged to {esc(bt['logged_to'])}.")))
    with c2, st.container(key="card_bcm"):
        if ev:
            st.html(h("<h3>Confusion matrix (your labelled images)</h3>"))
            show_plot(confusion_fig(ev["cm"], 380), "cm_batch")
        else:
            st.html(h("<h3>No labels found</h3><p class='mute'>Name the folders after the classes to get accuracy and a confusion matrix.</p>"))
    if ev:
        with st.container(key="card_bpc"):
            present = [i for i in range(len(CLASSES)) if ev["support"][i] > 0]
            st.html(h('<h3>Per-class report (your dataset)</h3><div class="scroll">' + table(
                ["Class", "Precision", "Recall", "F1", "Support"],
                [(CLASSES[i], f'{ev["precision"][i]:.2f}', f'{ev["recall"][i]:.2f}', f'{ev["f1"][i]:.2f}', int(ev["support"][i]))
                 for i in present] + [("Macro average", *(f"{x:.2f}" for x in ev["macro"]), int(ev["support"].sum()))]) + "</div>"))
    with st.container(key="card_btab"):
        shown = rows[:50]
        st.html(h(f'<h3>Results ({len(shown)} of {n} shown)</h3><div class="scroll">' + table(
            ["ID", "File", "Predicted", "Confidence", "Group"] + (["True", "OK"] if ev else []),
            [(r["id"], esc(Path(r["file"]).name), r["pred"], f'{r["conf"] * 100:.0f}%',
              f'<span class="pill {group_css(r["group"])}">{esc(r["group"])}</span>') +
             ((r["true"] or "–", "✓" if r["true_i"] == r["pred_i"] else "✗" if r["true_i"] is not None else "–") if ev else ())
             for r in shown]) + "</div>"))
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("pred_i", "true_i")} for r in rows])
        st.download_button("Download all results (CSV)", df.to_csv(index=False), "batch_classification.csv", "text/csv", key="dl_batch")


def classify_tab():
    try:
        get_session()
        ok, msg = True, "Model ready · ONNX Runtime (CPU)"
    except Exception as e:
        ok, msg = False, f"Model failed to load: {e}"
    a, b = st.columns([4, 1.6], vertical_alignment="bottom")
    a.html(h('<div class="bar"><h2>Classify a waste image</h2><div class="mute">Trained MobileNetV2 model (79.5% test accuracy). '
             'Images are processed by the app server and are not stored.</div></div>'))
    b.html(h(f'<div style="text-align:right"><span class="st">{esc(msg)}</span></div>'))
    if not ok:
        return
    mode = st.radio("Mode", ["Single image", "Batch / dataset"], horizontal=True, key="cls_mode", label_visibility="collapsed")
    if mode == "Single image":
        classify_single()
    else:
        classify_batch()


# =============================================================================== REPORTS
def confusion_fig(cm, height=420):
    cm = np.asarray(cm)
    p = styles.palette(ss.dark)
    fig = go.Figure(go.Heatmap(z=cm, x=CLASSES, y=CLASSES, text=cm, texttemplate="%{text}", showscale=False,
                               colorscale=[[0, "rgba(120,150,145,.12)"], [1, p["teal"]]], hovertemplate="True %{y}<br>Predicted %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="True label")
    fig.update_xaxes(tickangle=-35, title="Predicted label")
    return style_fig(fig, height)


def trend_fig(sel):
    p = styles.palette(ss.dark)
    fig = go.Figure()
    bins = [b for b in mon.bins if b.hist] if sel == "All bins" else [mon.find(sel)] if mon.find(sel) else []
    for b in bins:
        fig.add_trace(go.Scatter(x=b.ts, y=b.hist, mode="lines+markers", name=b.name,
                                 line=dict(width=3, color=p["teal"] if len(bins) == 1 else None), marker=dict(size=5),
                                 hovertemplate="%{x|%H:%M:%S}<br>%{y:.0f}%<extra>" + b.name + "</extra>"))
    fig.add_hline(y=mon.th, line_dash="dash", line_color="#ffb020", annotation_text=f"threshold {mon.th:g}%",
                  annotation_font_color=p["mute"])
    fig.update_yaxes(range=[0, 100], title="Fill %")
    return style_fig(fig, 300)


def reports_live():
    names = [b.name for b in mon.bins]
    a, b = st.columns([4, 2], vertical_alignment="bottom")
    a.html(h('<div class="bar"><h2>Reports and analytics</h2><div class="mute">Everything classified or measured in this session.</div></div>'))
    sel = b.selectbox("Choose bin", ["All bins"] + names, key="rep_bin", label_visibility="collapsed") if names else "All bins"

    c1, c2 = st.columns(2)
    with c1, st.container(key="card_counts"):
        mx = max(1, *ss.counts.values())
        st.html(h("<h3>Items classified by category</h3>" + "".join(
            f'<div class="row"><span>{c}</span><div class="pb"><b style="width:{ss.counts[c] / mx * 100:.0f}%"></b></div>'
            f'<span>{ss.counts[c]}</span></div>' for c in CLASSES) +
            ("" if ss.n_logged else '<p class="mute">No items yet. Classify an image to see counts here.</p>')))
    with c2, st.container(key="card_trend"):
        st.html(h("<h3>Fill trend</h3>"))
        if any(x.hist for x in mon.bins):
            show_plot(trend_fig(sel), "trend")
        else:
            st.html(h('<p class="mute">No readings yet. Start the live feed on the dashboard.</p>'))

    with st.container(key="card_clog"):
        rows = [(fmt_t(r["t"]), r["id"], r["k"], f'{r["p"] * 100:.0f}%',
                 f'<span class="pill {group_css(r["g"])}">{esc(r["g"])}</span>', esc(r["bin"])) for r in ss.clog[:10]]
        st.html(h('<h3>Recent classifications</h3><div class="scroll">' + table(
            ["Time", "Image", "Category", "Confidence", "Group", "Bin"], rows, "No classifications yet.") + "</div>"))
    with st.container(key="card_rlog"):
        rows = [(fmt_t(r["t"]), esc(r["bin"]), f'{r["d"]:.1f}', f'{r["fill"]:.0f}',
                 f'<span class="pill {r["status"]}">{mon.label(r["status"])}</span>') for r in mon.rlog[:12]]
        st.html(h('<h3>Recent bin readings</h3><div class="scroll">' + table(
            ["Time", "Bin", "D (cm)", "Fill %", "Status"], rows, "No readings yet. Start the live feed on the dashboard.") + "</div>"))

    d1, d2, d3 = st.columns(3)
    if mon.rlog:
        df = pd.DataFrame([{"time": r["t"].isoformat(timespec="seconds"), "bin": r["bin"], "distance_cm": r["d"],
                            "fill_pct": round(r["fill"], 1), "status": r["status"]} for r in mon.rlog])
        d1.download_button("Download bin readings (CSV)", df.to_csv(index=False), "bin_readings.csv", "text/csv", key="dl_readings")
    if ss.clog:
        df = pd.DataFrame([{"time": r["t"].isoformat(timespec="seconds"), "image": r["id"], "category": r["k"],
                            "confidence": round(r["p"], 3), "group": r["g"], "bin": r["bin"]} for r in ss.clog])
        d2.download_button("Download classifications (CSV)", df.to_csv(index=False), "classifications.csv", "text/csv", key="dl_cls")
    if mon.bins:
        df = pd.DataFrame([{"bin": b.name, "fill_pct": round(mon.pct(b) or 0, 1), "status": mon.label(mon.status(mon.pct(b))),
                            "distance_cm": b.last_d, "height_cm": b.H, "items_logged": b.items} for b in mon.bins])
        d3.download_button("Download bin summary (CSV)", df.to_csv(index=False), "bin_summary.csv", "text/csv", key="dl_sum")


def model_performance():
    hist = METRICS["history"]
    with st.container(key="card_perf"):
        rows = [(r[0], f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.2f}", r[4]) for r in METRICS["rows"]]
        rows.append(("<b>Macro average</b>", *(f"{x:.2f}" for x in METRICS["macro"]), METRICS["n_test"]))
        st.html(h(f'<h3>Model performance (test set)</h3><div class="big">{METRICS["accuracy"] * 100:.1f}%</div>'
                  f'<div class="mute">Overall test accuracy on {METRICS["n_test"]} unseen images · MobileNetV2 · RealWaste · '
                  f'70:15:15 split ({METRICS["split"]["train"]} / {METRICS["split"]["val"]} / {METRICS["split"]["test"]})</div>'
                  '<div class="scroll">' + table(["Class", "Precision", "Recall", "F1", "Support"], rows) + "</div>" +
                  note("Glass and Miscellaneous Trash are the hardest classes. Plastic is most often confused with Glass.")))
    c1, c2 = st.columns(2)
    with c1, st.container(key="card_perf_cm"):
        st.html(h("<h3>Confusion matrix (test set)</h3>"))
        show_plot(confusion_fig(METRICS["confusion_matrix"], 420), "cm_test")
    with c2, st.container(key="card_perf_curve"):
        st.html(h("<h3>Training curves</h3>"))
        p = styles.palette(ss.dark)
        ep = list(range(1, len(hist["acc"]) + 1))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ep, y=hist["acc"], name="train", mode="lines+markers", line=dict(color=p["teal"], width=3)))
        fig.add_trace(go.Scatter(x=ep, y=hist["val_acc"], name="validation", mode="lines+markers", line=dict(color="#4b8bff", width=3)))
        fig.add_vline(x=hist["phase1_epochs"] + 0.5, line_dash="dash", line_color=p["mute"],
                      annotation_text="fine-tuning starts", annotation_font_color=p["mute"])
        fig.update_xaxes(title="epoch"); fig.update_yaxes(title="accuracy", range=[0.4, 0.85])
        show_plot(style_fig(fig, 420), "curves")


# =============================================================================== PAGE
st.html(styles.css(ss.dark))
_, tg = st.columns([5, 1])
tg.toggle("Dark mode", key="dark", on_change=lambda: st.session_state.update(rerun=True))

if st.session_state.get("rerun"):
    st.session_state.pop("rerun", None)
    st.rerun()

st.html(h("""
<header class="glass hero"><div>
<div class="eyebrow">Intelligent Waste Classification and Bin-Filling Analysis</div>
<h1>Intelligent Waste Classification and Bin-Filling Analysis</h1>
<p class="sub">SIMATS Engineering · Guided by Dr. Usha T M</p>
<div class="chips"><span class="chip">RealWaste · 9 classes</span><span class="chip">MobileNetV2 transfer learning</span>
<span class="chip">70:15:15 split</span><span class="chip">Ultrasonic fill monitoring</span></div></div></header>"""))

tab_dash, tab_cls, tab_rep = st.tabs(["Bin dashboard", "Classify waste", "Reports"])

with tab_dash:
    st.fragment(run_every=live_interval())(dashboard)()
with tab_cls:
    classify_tab()
with tab_rep:
    st.fragment(run_every=live_interval())(reports_live)()
    model_performance()

st.html(h('<div class="appfoot">Team: Syed Suhel · G. Mohammad Shareef · Nikhil Kumar Reddy · Tarun Bolagani</div>'))
