"""Glass-morphism theme from the original HTML prototype, adapted for Streamlit (light + dark)."""

LIGHT = dict(
    bg0="#dcece7", o1="#7fd6c2", o2="#8fb8ff", o3="#ffd58a",
    glass="rgba(255,255,255,.55)", gb="rgba(255,255,255,.85)", ink="#0f2422", mute="#4b6460",
    line="rgba(15,36,34,.12)", teal="#0b7d6c", shadow="0 10px 30px rgba(20,60,55,.14)",
    chip="rgba(255,255,255,.6)", tube="rgba(255,255,255,.5)", pop="#ffffff", ringbg="#e6f1ee",
)
DARK = dict(
    bg0="#07131a", o1="#0e6b5e", o2="#1f4f9a", o3="#8a5a10",
    glass="rgba(255,255,255,.07)", gb="rgba(255,255,255,.16)", ink="#e9f4f1", mute="#9db6b1",
    line="rgba(255,255,255,.12)", teal="#43d0b6", shadow="0 10px 34px rgba(0,0,0,.35)",
    chip="rgba(255,255,255,.08)", tube="rgba(255,255,255,.06)", pop="#12262b", ringbg="#0d2229",
)

# tank colours per status (light, dark) -- same as the prototype
TANK = {"ok": ("#46dcc0", "#0e8f7e"), "warn": ("#ffd36b", "#e69a00"),
        "full": ("#ff8c7e", "#c8372d"), "idle": ("#b9c9c5", "#8aa09b")}


def palette(dark: bool) -> dict:
    return DARK if dark else LIGHT


def css(dark: bool) -> str:
    v = palette(dark)
    root = ";".join(f"--{k}:{val}" for k, val in v.items())
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Source+Sans+3:wght@400;600&display=swap');
:root{{{root};color-scheme:{'dark' if dark else 'light'}}}

/* ---------- page shell ---------- */
.stApp{{background:
  radial-gradient(520px 420px at 8% 6%,var(--o1),transparent 70%),
  radial-gradient(560px 460px at 92% 12%,var(--o2),transparent 70%),
  radial-gradient(600px 500px at 60% 100%,var(--o3),transparent 70%),var(--bg0);
  background-attachment:fixed;font-family:"Source Sans 3",system-ui,sans-serif;color:var(--ink)}}
[data-testid="stHeader"]{{background:transparent}}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{{display:none}}
.stMainBlockContainer,[data-testid="stMainBlockContainer"],.block-container{{max-width:1100px;padding:1.2rem 18px 3rem}}
h1,h2,h3,h4{{font-family:"Bricolage Grotesque",system-ui,sans-serif!important;letter-spacing:-.015em;color:var(--ink)!important}}
[data-testid="stHtml"],[data-testid="stMarkdown"] *,[data-testid="stCaptionContainer"] *,
[data-testid="stWidgetLabel"] *,.stApp label,.stApp label *{{color:var(--ink)}}
[data-testid="stCaptionContainer"] *{{color:var(--mute)}}

/* ---------- glass primitives (from the prototype) ---------- */
.glass,[class*="st-key-card_"]{{background:var(--glass);border:1px solid var(--gb);border-radius:20px;
  backdrop-filter:blur(18px) saturate(150%);-webkit-backdrop-filter:blur(18px) saturate(150%);
  box-shadow:var(--shadow),inset 0 1px 0 rgba(255,255,255,.25)}}
[class*="st-key-card_"]{{padding:18px 20px;margin-bottom:6px}}
.hero{{margin:6px 0 16px;padding:26px 26px 22px;display:flex;flex-wrap:wrap;gap:18px;justify-content:space-between;align-items:flex-end}}
.hero h1{{font-size:clamp(24px,4.4vw,40px);font-weight:800;max-width:680px;line-height:1.1;margin:0;padding:0}}
.eyebrow{{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--teal);font-weight:600;margin-bottom:8px}}
.sub{{color:var(--mute);margin:10px 0 0;font-size:15px}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}}
.chip{{padding:4px 12px;border-radius:99px;background:var(--chip);border:1px solid var(--gb);font-size:13px;font-weight:600}}
.grid{{display:grid;gap:16px}}.g4{{grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}}
.g3{{grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}}.g2{{grid-template-columns:repeat(auto-fit,minmax(320px,1fr))}}
.card{{padding:20px}}.kpi{{padding:16px 18px}}.kpi .big{{font-size:30px}}
.big{{font:800 36px "Bricolage Grotesque",sans-serif;line-height:1.1}}
.mute{{color:var(--mute)!important;font-size:14px}}
.bar{{margin:4px 0 8px}}.bar h2{{margin:0;font-size:26px;font-weight:800}}
.bin{{display:flex;gap:16px;align-items:flex-end}}
.bin h3{{margin:0 0 2px;font-size:19px}}
.tank{{width:64px;height:160px;border-radius:20px;background:var(--tube);border:1px solid var(--gb);position:relative;overflow:hidden;flex:none;box-shadow:inset 0 0 18px rgba(255,255,255,.12)}}
.lvl{{position:absolute;left:0;right:0;bottom:0;background:linear-gradient(180deg,var(--c1),var(--c2));transition:height 1s cubic-bezier(.2,.8,.2,1)}}
.lvl::before{{content:"";position:absolute;left:-50%;top:-9px;width:200%;height:18px;background:var(--c1);border-radius:46%;opacity:.9}}
@keyframes wave{{to{{transform:translateX(25%)}}}}
.tank i{{position:absolute;left:0;right:0;border-top:2px dashed var(--ink);opacity:.45}}
.pill{{display:inline-block;padding:3px 12px;border-radius:99px;font-size:13px;font-weight:600;background:var(--chip);border:1px solid var(--gb);color:var(--ink)}}
.pill.warn,.pill.o{{background:#ffc247;color:#2b1c00;border-color:#ffc247}}.pill.full{{background:#e5483c;color:#fff;border-color:#e5483c}}
.pill.g{{background:#2fb26c;color:#04210f;border-color:#2fb26c}}.pill.b{{background:#4b8bff;color:#fff;border-color:#4b8bff}}
ul.al{{list-style:none;margin:8px 0 0;padding:0}}ul.al li{{padding:9px 0;border-bottom:1px solid var(--line)}}ul.al li:last-child{{border:0}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px;background:#e5483c}}
.row{{display:grid;grid-template-columns:140px 1fr 44px;gap:8px;align-items:center;font-size:14px;margin:6px 0}}
.row span:last-child{{text-align:right}}
.pb{{height:10px;background:var(--tube);border-radius:6px;overflow:hidden;border:1px solid var(--line)}}
.pb b{{display:block;height:100%;background:linear-gradient(90deg,var(--teal),var(--o2));border-radius:6px;transition:width .6s}}
.ringw{{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:10px 0}}
.ring{{width:86px;height:86px;border-radius:50%;position:relative;display:grid;place-items:center;
  background:conic-gradient(var(--teal) calc(var(--p)*1%),var(--tube) 0)}}
.ring::before{{content:"";position:absolute;inset:9px;border-radius:50%;background:var(--ringbg)}}
.ring span{{position:relative;font:700 16px "Source Sans 3",sans-serif}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}
td,th{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap;color:var(--ink)}}
th{{color:var(--mute);font-weight:600}}
.note{{font-size:13px;color:var(--mute);border-left:3px solid var(--o3);padding-left:10px;margin-top:12px}}
.st{{font-size:13px;font-weight:600;padding:4px 12px;border-radius:99px;background:var(--chip);border:1px solid var(--gb);display:inline-block;margin:0 6px 6px 0}}
.live-dot{{display:inline-block;width:9px;height:9px;border-radius:50%;background:#2fb26c;margin-right:7px;animation:pulse 1.4s ease-in-out infinite}}
.live-dot.off{{background:#9aa9a6;animation:none}}
@keyframes pulse{{0%,100%{{box-shadow:0 0 0 0 rgba(47,178,108,.55)}}50%{{box-shadow:0 0 0 7px rgba(47,178,108,0)}}}}
.pipe{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin-top:10px}}
.stage{{padding:12px 14px;border-radius:14px;background:var(--chip);border:1px solid var(--gb);transition:all .4s}}
.stage b{{display:block;font-size:14px}}.stage small{{color:var(--mute);font-size:12.5px}}
.stage .n{{display:inline-grid;place-items:center;width:20px;height:20px;border-radius:50%;background:var(--teal);color:#fff;font-size:12px;margin-right:7px}}
.stage.on{{border-color:var(--teal);box-shadow:0 0 0 3px color-mix(in srgb,var(--teal) 28%,transparent)}}
.stage.alert{{border-color:#e5483c;box-shadow:0 0 0 3px rgba(229,72,60,.25)}}
.thumb-note{{text-align:center}}

/* ---------- Streamlit widgets re-skinned ---------- */
[role="tablist"],[data-baseweb="tab-list"]{{background:var(--glass)!important;border:1px solid var(--gb)!important;border-radius:99px!important;padding:5px!important;gap:4px!important;
  width:max-content!important;max-width:100%;backdrop-filter:blur(18px);box-shadow:var(--shadow)!important;overflow-x:auto}}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"],.react-aria-SelectionIndicator{{display:none!important}}
[data-testid="stTabs"]>[data-orientation]{{border-bottom:none!important;box-shadow:none!important}}
[role="tab"]{{border-radius:99px!important;padding:9px 22px!important;height:auto!important;background:transparent!important;border:0!important;box-shadow:none!important}}
[role="tab"] p,[role="tab"] *{{color:var(--mute)!important;font-weight:600;font-size:16px}}
[role="tab"][aria-selected="true"]{{background:var(--teal)!important}}
[role="tab"][aria-selected="true"] *{{color:#fff!important}}
[role="tabpanel"]{{padding-top:18px}}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"],.stDownloadButton button,[data-testid="stBaseButton-secondaryFormSubmit"]{{
  border-radius:12px;font-weight:600;padding:.45rem 1rem;border:1px solid var(--gb)}}
[data-testid="stBaseButton-primary"]{{background:var(--teal);color:#fff;border-color:var(--teal)}}
[data-testid="stBaseButton-primary"] *{{color:#fff!important}}
[data-testid="stBaseButton-secondary"],.stDownloadButton button{{background:var(--chip);color:var(--ink)}}
[data-testid="stBaseButton-secondary"] *,.stDownloadButton button *{{color:var(--ink)!important}}
button:disabled{{opacity:.5}}
input,textarea,[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div{{background:var(--chip)!important;color:var(--ink)!important;
  border-radius:10px;-webkit-text-fill-color:var(--ink)}}
[data-baseweb="select"] *,[data-baseweb="input"] *{{color:var(--ink)}}
[data-testid="stNumberInput"] button{{background:var(--chip);color:var(--ink)}}
[data-baseweb="popover"],[data-baseweb="popover"] ul,[data-baseweb="menu"],[role="listbox"]{{background:var(--pop)!important;color:var(--ink)!important}}
[data-baseweb="popover"] *,[role="listbox"] *{{color:var(--ink)}}
[data-testid="stFileUploaderDropzone"]{{background:var(--chip);border:2px dashed var(--gb);border-radius:16px}}
[data-testid="stFileUploaderDropzone"] *{{color:var(--ink)}}
[data-testid="stFileUploaderDropzone"] button{{background:var(--glass);border:1px solid var(--gb)}}
[data-testid="stFileUploaderFile"] *{{color:var(--ink)}}
[data-testid="stSelectbox"] div,[data-testid="stFileUploaderFile"],[data-testid="stFileUploaderFile"] div{{background-color:transparent!important}}
[data-testid="stNumberInput"] div,[data-testid="stTextInput"] div{{background-color:transparent!important}}
[data-testid="stNumberInputContainer"],[data-testid="stTextInput"] [data-baseweb="input"],[data-testid="stNumberInput"] [data-baseweb="input"]{{
  background-color:var(--chip)!important;border:1px solid var(--gb)!important;border-radius:10px!important}}
[data-testid="stNumberInput"] input{{background:transparent!important;color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important}}
[data-testid="stTextInput"] input{{background:var(--chip)!important;border:1px solid var(--gb)!important;border-radius:10px!important;padding:8px 12px!important;color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important}}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary div,[data-testid="stExpander"] details>div{{background:transparent!important}}
code,[data-testid="stMarkdown"] code{{background:var(--chip)!important;color:var(--teal)!important;border-radius:6px;padding:1px 6px}}
[data-testid="stNumberInput"] button{{background:transparent!important;color:var(--ink)!important}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div{{background-color:var(--chip)!important;border:1px solid var(--gb)!important}}
[data-testid="stCameraInput"] *{{color:var(--ink)}}
[data-testid="stExpander"] details{{background:var(--glass);border:1px solid var(--gb);border-radius:16px}}
[data-testid="stExpander"] summary *{{color:var(--ink)}}
[data-testid="stSlider"] *{{color:var(--ink)}}
[data-testid="stToast"]{{background:var(--pop)!important}}[data-testid="stToast"] *{{color:var(--ink)!important}}
[data-testid="stProgress"] *{{color:var(--ink)}}
[data-testid="stRadio"] label{{background:var(--chip);border:1px solid var(--gb);border-radius:99px;padding:4px 14px 4px 10px}}
.appfoot{{text-align:center;color:var(--mute);font-size:13px;padding:26px 18px 6px}}
@media (prefers-reduced-motion:reduce){{.lvl,.lvl::before,.pb b,.live-dot{{transition:none;animation:none}}}}
</style>"""
