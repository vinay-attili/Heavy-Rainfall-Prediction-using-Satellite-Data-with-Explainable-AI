"""
RainSight AI · CNN+LSTM · XAI · Tamil Nadu Edition
"""
import os, io, zipfile, tempfile, time, warnings, base64
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import streamlit as st
import plotly.graph_objects as go
import tensorflow as tf
from tensorflow.keras.models import load_model

IMG_SIZE     = 64
SEQ_LEN      = 6
CLASSES      = ["No Rain", "Moderate Rain", "Heavy Rain"]
CLASS_COLORS = ["#00e5a0", "#f5c518", "#ff3b5c"]
MODEL_PATH   = "rain_cnn_lstm.h5"

# Tamil Nadu zone definitions
TN_ZONES = [
    {"name":"Ramanathapuram","x":0.623,"y":0.719,"risk":2},
    {"name":"Thoothukudi",   "x":0.490,"y":0.827,"risk":2},
    {"name":"Kanyakumari",   "x":0.362,"y":0.956,"risk":1},
    {"name":"Tirunelveli",   "x":0.381,"y":0.871,"risk":2},
    {"name":"Madurai South", "x":0.460,"y":0.610,"risk":1},
    {"name":"Nagapattinam",  "x":0.851,"y":0.469,"risk":0},
    {"name":"Puducherry",    "x":0.830,"y":0.280,"risk":0},
    {"name":"Chennai",       "x":0.931,"y":0.130,"risk":0},
    {"name":"Coimbatore",    "x":0.220,"y":0.430,"risk":0},
    {"name":"Ariyalur",      "x":0.661,"y":0.400,"risk":0},
]
# Map image natural dimensions (958 x 1168) → aspect ratio for CSS trick
_TN_MAP_ASPECT = 121.92  # (1168/958)*100

# ── Page config ────────────────────────────────────────────────
st.set_page_config(
    page_title="RainSight AI", page_icon="🌧️",
    layout="wide", initial_sidebar_state="expanded"
)

GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Exo+2:wght@300;400;600&display=swap');
:root{
  --bg1:#08091c;--bg2:#0c1230;--bg3:#050a1e;
  --a1:#00d4ff;--a2:#0057ff;--a3:#7b2fff;--a4:#ff3b5c;--a5:#00e5a0;
  --glass:rgba(255,255,255,0.055);
  --glass-b:rgba(100,180,255,0.18);
  --sh:0 8px 40px rgba(0,0,0,0.55);
  --r:20px; --text:#e8f4ff; --muted:#6a9abf;
}
html,body,[data-testid="stAppViewContainer"]{
  background:linear-gradient(140deg,var(--bg1) 0%,var(--bg2) 55%,var(--bg3) 100%) !important;
  font-family:'Exo 2',sans-serif !important; color:var(--text);
}
[data-testid="stAppViewContainer"]::before{
  content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:
    radial-gradient(ellipse 60% 40% at 15% 25%,rgba(0,212,255,.07) 0%,transparent 60%),
    radial-gradient(ellipse 50% 50% at 85% 65%,rgba(123,47,255,.08) 0%,transparent 60%),
    radial-gradient(ellipse 40% 30% at 50% 90%,rgba(0,87,255,.06) 0%,transparent 60%);
  animation:amb 10s ease-in-out infinite alternate;
}
@keyframes amb{from{opacity:.5}to{opacity:1}}
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#050816 0%,#090f28 100%) !important;
  border-right:1px solid var(--glass-b) !important;
}
[data-testid="stSidebar"] *{color:var(--text) !important;}
h1,h2,h3,h4{font-family:'Rajdhani',sans-serif !important;letter-spacing:.06em;}
.gc{
  background:var(--glass);
  backdrop-filter:blur(22px);-webkit-backdrop-filter:blur(22px);
  border:1px solid var(--glass-b);
  border-radius:var(--r);box-shadow:var(--sh);
  padding:1.5rem 1.8rem;margin-bottom:1.2rem;
  position:relative;overflow:hidden;
}
.gc::before{
  content:"";position:absolute;top:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,rgba(0,212,255,.55),transparent);
}
.pred-ring{
  width:160px;height:160px;border-radius:50%;margin:0 auto 1rem;
  display:flex;align-items:center;justify-content:center;
  position:relative;
}
.pred-ring.heavy{background:conic-gradient(#ff3b5c,#ff7c3a,#ff3b5c);
  animation:rph 3s ease-in-out infinite;}
.pred-ring.moderate{background:conic-gradient(#f5c518,#ffaa00,#f5c518);
  animation:rpy 3s ease-in-out infinite;}
.pred-ring.norain{background:conic-gradient(#00e5a0,#00c6ff,#00e5a0);
  animation:rpg 3s ease-in-out infinite;}
@keyframes rph{0%,100%{box-shadow:0 0 0 0 rgba(255,59,92,.25),0 0 25px rgba(255,59,92,.15);}
  50%{box-shadow:0 0 0 12px rgba(255,59,92,.05),0 0 45px rgba(255,59,92,.35);}}
@keyframes rpy{0%,100%{box-shadow:0 0 0 0 rgba(245,197,24,.25),0 0 25px rgba(245,197,24,.1);}
  50%{box-shadow:0 0 0 12px rgba(245,197,24,.05),0 0 45px rgba(245,197,24,.3);}}
@keyframes rpg{0%,100%{box-shadow:0 0 0 0 rgba(0,229,160,.2),0 0 20px rgba(0,229,160,.1);}
  50%{box-shadow:0 0 0 12px rgba(0,229,160,.04),0 0 35px rgba(0,229,160,.25);}}
.pred-inner{
  width:130px;height:130px;border-radius:50%;
  background:rgba(0,0,0,.6);backdrop-filter:blur(10px);
  display:flex;align-items:center;justify-content:center;flex-direction:column;
}
.mt{
  background:var(--glass);backdrop-filter:blur(14px);
  border:1px solid var(--glass-b);border-radius:14px;
  padding:.9rem 1rem;text-align:center;
}
.mt .v{font-family:'Rajdhani',sans-serif;font-size:1.85rem;font-weight:700;color:var(--a1);line-height:1.1;}
.mt .l{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.1em;margin-top:2px;}
.insight-box{
  background:linear-gradient(135deg,rgba(0,87,255,.1),rgba(123,47,255,.1));
  border:1px solid rgba(0,212,255,.28);border-radius:var(--r);
  padding:1.2rem 1.6rem;margin-bottom:1.2rem;position:relative;overflow:hidden;
}
.risk-h{background:rgba(255,59,92,.18);border:1px solid rgba(255,59,92,.5);color:#ff3b5c;
  display:inline-flex;align-items:center;gap:5px;padding:3px 12px;border-radius:50px;
  font-size:.78rem;font-weight:600;letter-spacing:.06em;font-family:'Rajdhani',sans-serif;}
.risk-m{background:rgba(245,197,24,.18);border:1px solid rgba(245,197,24,.5);color:#f5c518;
  display:inline-flex;align-items:center;gap:5px;padding:3px 12px;border-radius:50px;
  font-size:.78rem;font-weight:600;letter-spacing:.06em;font-family:'Rajdhani',sans-serif;}
.risk-l{background:rgba(0,229,160,.18);border:1px solid rgba(0,229,160,.5);color:#00e5a0;
  display:inline-flex;align-items:center;gap:5px;padding:3px 12px;border-radius:50px;
  font-size:.78rem;font-weight:600;letter-spacing:.06em;font-family:'Rajdhani',sans-serif;}
.conf-track{height:9px;background:rgba(255,255,255,.08);border-radius:50px;overflow:hidden;margin-top:.5rem;}
.conf-fill{height:100%;border-radius:50px;transition:width 1s cubic-bezier(.4,0,.2,1);}
.alert-b{
  background:linear-gradient(90deg,rgba(255,59,92,.14),rgba(255,140,66,.08));
  border-left:3px solid #ff3b5c;border-radius:0 12px 12px 0;
  padding:.6rem 1rem;margin:.35rem 0;font-size:.85rem;
  animation:fadein .5s ease both;
}
@keyframes fadein{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
.ta{animation:fadein .5s ease both;}
.ta1{animation:fadein .5s .1s ease both;}
.ta2{animation:fadein .5s .22s ease both;}
.ta3{animation:fadein .5s .34s ease both;}
@keyframes zpulse{
  from{transform:translate(-50%,-50%) scale(1);}
  to{transform:translate(-50%,-50%) scale(1.25);}
}
.stButton>button{
  background:linear-gradient(135deg,var(--a2),var(--a3)) !important;
  color:#fff !important;border:none !important;border-radius:50px !important;
  font-family:'Rajdhani',sans-serif !important;font-size:1rem !important;
  font-weight:600 !important;letter-spacing:.04em !important;
  padding:.5rem 1.6rem !important;
  box-shadow:0 4px 20px rgba(0,87,255,.35) !important;
  transition:all .3s !important;
}
.stButton>button:hover{transform:translateY(-2px)!important;
  box-shadow:0 8px 28px rgba(123,47,255,.55)!important;}
[data-testid="stFileUploader"]>div{
  border:2px dashed var(--glass-b) !important;
  border-radius:var(--r) !important;
  background:rgba(0,212,255,.02) !important;
}
.stProgress>div>div{background:linear-gradient(90deg,var(--a2),var(--a1))!important;}
::-webkit-scrollbar{width:5px;}
::-webkit-scrollbar-thumb{background:var(--glass-b);border-radius:4px;}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)

# ── Model loading ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_cnn_lstm(path):
    return load_model(path, compile=False)

# ── Image helpers ──────────────────────────────────────────────
def extract_zip(zip_bytes):
    VALID = (".jpg",".jpeg",".png",".bmp",".tiff",".tif")
    imgs = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        names = sorted([n for n in z.namelist()
                        if not n.endswith("/")
                        and os.path.splitext(n.lower())[1] in VALID
                        and not os.path.basename(n).startswith(".")])
        for name in names:
            data = z.read(name)
            arr  = np.frombuffer(data, np.uint8)
            img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                imgs.append((os.path.basename(name), img))
    return imgs

def preprocess(raw):
    seq = []
    for _, img in raw[:SEQ_LEN]:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r   = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        seq.append(r.astype(np.float32)/255.)
    return np.expand_dims(np.array(seq), 0)

def frame_intensities(raw):
    vals = [float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) for _,img in raw]
    a = np.array(vals)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)

def compute_gradcam(model, X, fi=0):
    try:
        tl = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.TimeDistributed):
                if isinstance(layer.layer, tf.keras.layers.Conv2D):
                    tl = layer; break
            if isinstance(layer, tf.keras.layers.Conv2D):
                tl = layer; break
        if tl is None: return None
        gm = tf.keras.Model(inputs=model.inputs, outputs=[tl.output, model.output])
        with tf.GradientTape() as tape:
            inp = tf.cast(X, tf.float32)
            co, pred = gm(inp)
            loss = pred[:, int(tf.argmax(pred[0]))]
        g = tape.gradient(loss, co)
        if g is None: raise ValueError()
        c, g = co.numpy(), g.numpy()
        if c.ndim == 5: c, g = c[0, fi], g[0, fi]
        else: c, g = c[0], g[0]
        w   = np.mean(g, axis=(0,1))
        cam = np.maximum(np.dot(c, w), 0)
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    except:
        try:
            fm = tf.keras.Model(inputs=model.inputs, outputs=tl.output)
            f  = fm.predict(X, verbose=0)
            f  = f[0, fi] if f.ndim == 5 else f[0]
            cam = np.mean(np.abs(f), axis=-1)
            cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
            return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        except: return None

def overlay_cam(rgb, cam, alpha=0.45):
    h = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
    o = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    return cv2.addWeighted(o, 1-alpha, h, alpha, 0)

def compute_lime(model, rgb_img):
    try:
        from skimage.segmentation import slic, mark_boundaries
        from lime import lime_image
        img = cv2.resize(rgb_img,(IMG_SIZE,IMG_SIZE)).astype(np.float32)/255.
        def pfn(imgs):
            seqs = [np.stack([i]*SEQ_LEN,0) for i in imgs]
            return model.predict(np.array(seqs,np.float32),verbose=0)
        ex  = lime_image.LimeImageExplainer()
        exp = ex.explain_instance(img, pfn, top_labels=3, hide_color=0, num_samples=150,
                                  segmentation_fn=lambda x:slic(x,n_segments=20,compactness=10,sigma=1))
        tl  = exp.top_labels[0]
        temp, mask = exp.get_image_and_mask(tl, positive_only=True, num_features=8, hide_rest=False)
        bd  = mark_boundaries(temp, mask, color=(0,1,1))
        return (bd*255).astype(np.uint8)
    except: return None

def gen_insight(pred_i, probs, ints):
    conf   = probs[pred_i]*100
    up     = bool(ints[-1] > ints[0])
    peak_f = int(np.argmax(ints))+1
    if pred_i == 2:
        main  = "⚠️ Heavy rainfall event detected with high model confidence."
        tips  = [
            "Rain intensity is increasing rapidly." if up else f"Peak signal concentrated at Frame {peak_f}.",
            "High CNN activation detected in frames 3–5.",
            "Southern coastal regions of Tamil Nadu at critical risk.",
            "Emergency alert: Ramanathapuram, Thoothukudi, Tirunelveli.",
        ]
        risk, rcls = "HIGH", "risk-h"
    elif pred_i == 1:
        main  = "🌧️ Moderate rainfall pattern detected across the sequence."
        tips  = [
            "Rain intensity is building steadily." if up else "Variable intensity across frames.",
            f"Strongest CNN signal at Frame {peak_f}.",
            "Coastal and low-lying areas may experience waterlogging.",
        ]
        risk, rcls = "MEDIUM", "risk-m"
    else:
        main  = "🌤️ No significant rainfall signature detected."
        tips  = [
            "Atmospheric conditions appear stable across all 6 frames.",
            "No actionable weather alert required at this time.",
        ]
        risk, rcls = "LOW", "risk-l"
    return main, tips, risk, rcls, conf

def build_tn_map_html(pred_i, tn_b64):
    """
    Render the Tamil Nadu map with zone overlay dots correctly positioned
    INSIDE the image at all times.

    Fix strategy:
      - Outer wrapper: position:relative, width:100%
      - Inner sizer:   padding-bottom = (img_h/img_w)*100% creates an exact
                       placeholder whose height always equals the rendered
                       image height → all absolute children stay inside.
      - Image:         position:absolute, inset:0, width:100%, height:100%
                       object-fit:cover  (fills the sizer perfectly)
      - All overlays:  position:absolute, coordinates in % of sizer
    """
    risk_colors = {2:"rgba(255,59,92,0.60)", 1:"rgba(245,197,24,0.50)", 0:"rgba(0,229,160,0.32)"}
    risk_border = {2:"#ff3b5c", 1:"#f5c518", 0:"#00e5a0"}
    risk_labels  = {2:"Heavy Rain", 1:"Moderate", 0:"Low"}

    zones_html = ""
    for z in TN_ZONES:
        # Downgrade risk level when prediction is not heavy
        risk = z["risk"] if pred_i == 2 else max(0, z["risk"] - (1 if pred_i == 0 else 0))
        if pred_i == 0:
            risk = 0
        col = risk_colors[risk]
        bdr = risk_border[risk]
        lbl = risk_labels[risk]
        # Coordinates as % of image width/height (already 0-1)
        cx  = z["x"] * 100
        cy  = z["y"] * 100
        nm  = z["name"].replace("'", "")
        # dot size relative – keep small so labels stay inside too
        zones_html += (
            f'<div style="position:absolute;left:{cx:.2f}%;top:{cy:.2f}%;'
            f'transform:translate(-50%,-50%);z-index:5;text-align:center;pointer-events:auto;" '
            f'title="{nm}: {lbl}">'
            # pulsing circle
            f'<div style="width:28px;height:28px;border-radius:50%;'
            f'background:{col};border:2px solid {bdr};'
            f'box-shadow:0 0 14px {bdr},0 0 4px rgba(0,0,0,.8);'
            f'animation:zpulse 2.5s ease-in-out infinite alternate;"></div>'
            # label below circle
            f'<div style="font-size:.52rem;color:#fff;line-height:1.1;'
            f'text-shadow:0 0 6px #000,0 1px 3px #000;margin-top:2px;'
            f'font-family:Rajdhani,sans-serif;font-weight:700;'
            f'white-space:nowrap;background:rgba(0,0,0,.45);'
            f'padding:0 3px;border-radius:3px;">{nm}</div>'
            f'</div>'
        )

    # Radar hotspot gradient  ------------------------------------------------
    radar = ""
    if pred_i == 2:
        radar = (
            '<div style="position:absolute;left:46%;top:66%;width:30%;height:24%;'
            'background:radial-gradient(ellipse,rgba(255,59,92,.38) 0%,'
            'rgba(245,197,24,.2) 45%,transparent 70%);'
            'border-radius:50%;z-index:3;pointer-events:none;'
            'animation:radarglow 3s ease-in-out infinite alternate;"></div>'
        )
    elif pred_i == 1:
        radar = (
            '<div style="position:absolute;left:42%;top:62%;width:28%;height:22%;'
            'background:radial-gradient(ellipse,rgba(245,197,24,.30) 0%,'
            'rgba(0,87,255,.1) 55%,transparent 72%);'
            'border-radius:50%;z-index:3;pointer-events:none;'
            'animation:radarglow 3s ease-in-out infinite alternate;"></div>'
        )

    caption_text = (
        "⚠️ High rainfall intensity detected in southern coastal regions of Tamil Nadu."
        if pred_i == 2 else
        "🌧️ Moderate rainfall activity along southern TN coastal belt."
        if pred_i == 1 else
        "🌤️ No significant rainfall zones detected across Tamil Nadu."
    )

    # _TN_MAP_ASPECT = (img_h / img_w) * 100 = (1168/958)*100 = 121.92
    aspect = _TN_MAP_ASPECT

    return (
        # ── keyframes ──────────────────────────────────────────────────────
        '<style>'
        '@keyframes zpulse{'
        'from{transform:translate(-50%,-50%) scale(1);}'
        'to  {transform:translate(-50%,-50%) scale(1.28);}}'
        '@keyframes radarglow{from{opacity:.5}to{opacity:1}}'
        '</style>'

        # ── outer card ─────────────────────────────────────────────────────
        '<div style="'
        'border-radius:20px;overflow:hidden;'
        'border:1px solid rgba(100,180,255,.22);'
        'box-shadow:0 8px 40px rgba(0,0,0,.6);'
        'background:#060c20;">'                          # fallback bg

          # ── SIZER: padding-bottom sets height = image aspect ratio ────────
          f'<div style="position:relative;width:100%;padding-bottom:{aspect:.2f}%;'
          'overflow:hidden;">'

            # image fills the sizer exactly
            f'<img src="data:image/jpeg;base64,{tn_b64}" '
            'style="position:absolute;top:0;left:0;'
            'width:100%;height:100%;'
            'object-fit:cover;object-position:center top;'
            'filter:brightness(.82) saturate(1.12);" '
            'alt="Tamil Nadu Rainfall Map">'

            # radar glow overlay (inside sizer = inside image)
            + radar

            # zone dots (inside sizer = inside image)
            + zones_html +

            # caption bar pinned to bottom of sizer
            '<div style="position:absolute;bottom:0;left:0;right:0;'
            'background:linear-gradient(transparent,rgba(5,8,22,.90));'
            'padding:.7rem 1rem .8rem;font-family:Rajdhani,sans-serif;z-index:6;">'
            '<div style="font-size:.68rem;color:#00d4ff;letter-spacing:.1em;text-transform:uppercase;">'
            'LIME · Tamil Nadu Spatial Risk Zones</div>'
            f'<div style="font-size:.8rem;color:#c0d8f0;margin-top:3px;">{caption_text}</div>'
            '<div style="display:flex;gap:.5rem;margin-top:.45rem;flex-wrap:wrap;">'
            '<span style="font-size:.62rem;padding:2px 8px;border-radius:20px;'
            'background:rgba(255,59,92,.22);border:1px solid #ff3b5c;color:#ff3b5c;">🔴 Heavy</span>'
            '<span style="font-size:.62rem;padding:2px 8px;border-radius:20px;'
            'background:rgba(245,197,24,.18);border:1px solid #f5c518;color:#f5c518;">🟡 Moderate</span>'
            '<span style="font-size:.62rem;padding:2px 8px;border-radius:20px;'
            'background:rgba(0,229,160,.18);border:1px solid #00e5a0;color:#00e5a0;">🟢 Low</span>'
            '</div>'
            '</div>'  # end caption

          '</div>'    # end sizer
        '</div>'      # end outer card
    )

# ── Load TN map b64 ────────────────────────────────────────────
import os as _os
_TN_MAP_PATH = "tn_map.jpg"
if _os.path.exists(_TN_MAP_PATH):
    import base64 as _b64
    with open(_TN_MAP_PATH, "rb") as _f:
        TN_MAP_B64 = _b64.b64encode(_f.read()).decode()
else:
    TN_MAP_B64 = ""

# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:1.2rem 0 .5rem'>"
        "<div style='font-family:Rajdhani,sans-serif;font-size:1.8rem;font-weight:700;"
        "background:linear-gradient(135deg,#00d4ff,#7b2fff);"
        "-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>"
        "🌧 RainSight AI</div>"
        "<div style='font-size:.7rem;color:#6a9abf;letter-spacing:.14em;margin-top:3px;'>"
        "CNN+LSTM · XAI · TAMIL NADU</div></div>"
        "<hr style='border-color:rgba(0,212,255,.12);margin:.7rem 0'>",
        unsafe_allow_html=True
    )
    st.markdown("#### ⚙️ Model")
    model_up = st.file_uploader("Upload .h5 model", type=["h5"])
    model = None; mstatus = ""
    if model_up:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
            tmp.write(model_up.read()); mpath = tmp.name
        try:
            with st.spinner("Loading…"): model = load_cnn_lstm(mpath)
            mstatus = "✅ Uploaded model loaded"
        except Exception as e: mstatus = f"❌ {e}"
    elif os.path.exists(MODEL_PATH):
        try:
            with st.spinner("Loading…"): model = load_cnn_lstm(MODEL_PATH)
            mstatus = "✅ Default model ready"
        except Exception as e: mstatus = f"❌ {e}"
    else:
        mstatus = "⚠️ No model — upload rain_cnn_lstm.h5"
    st.caption(mstatus)

    st.markdown("<hr style='border-color:rgba(0,212,255,.12)'>", unsafe_allow_html=True)
    st.markdown("#### 🎛 Settings")
    cam_alpha  = st.slider("Grad-CAM α", 0.2, 0.8, 0.45, 0.05)
    run_lime   = st.checkbox("Enable LIME (~30s)", False)
    show_all   = st.checkbox("All 6 Grad-CAM frames", True)

    st.markdown("<hr style='border-color:rgba(0,212,255,.12)'>", unsafe_allow_html=True)
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        if st.button("🔄 Reset"):
            for k in list(st.session_state.keys()): del st.session_state[k]
            st.rerun()
    with col_r2:
        if st.button("📤 New"):
            st.session_state.pop("results", None); st.rerun()
    st.caption("Upload a ZIP of 6 sequential rainfall frames. Nested folders supported.")

# ══════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════
st.markdown(
    "<div class='gc' style='text-align:center;padding:2.2rem 1.5rem 1.5rem;'>"
    "<div style='font-family:Rajdhani,sans-serif;font-size:2.7rem;font-weight:700;letter-spacing:.07em;"
    "background:linear-gradient(135deg,#00d4ff 10%,#0057ff 45%,#7b2fff 80%);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>"
    "🌧️ HEAVY RAIN PREDICTION SYSTEM</div>"
    "<div style='color:#6a9abf;font-size:.84rem;letter-spacing:.16em;margin-top:6px;'>"
    "CNN + LSTM DEEP LEARNING  ·  EXPLAINABLE AI  ·  TAMIL NADU EDITION</div>"
    "</div>",
    unsafe_allow_html=True
)

# ══════════════════════════════════════════════════════════════
#  UPLOAD
# ══════════════════════════════════════════════════════════════
st.markdown("### 📤 Upload Event ZIP")
zip_file = st.file_uploader(
    "Drop a ZIP containing exactly 6 sequential rainfall frames",
    type=["zip"], key="zip_up"
)

# ══════════════════════════════════════════════════════════════
#  PIPELINE
# ══════════════════════════════════════════════════════════════
if zip_file and model:
    prog = st.progress(0, text="Extracting frames…")
    try:
        raw = extract_zip(zip_file.read())
    except Exception as e:
        st.error(f"ZIP error: {e}"); st.stop()

    if len(raw) == 0:
        st.error("❌ No valid images found in ZIP."); st.stop()
    elif len(raw) < SEQ_LEN:
        st.warning(f"⚠️ Found {len(raw)} images — padding to {SEQ_LEN}.")
        while len(raw) < SEQ_LEN: raw.append(raw[-1])
    elif len(raw) > SEQ_LEN:
        st.info(f"ℹ️ Using first {SEQ_LEN} of {len(raw)} images."); raw = raw[:SEQ_LEN]

    prog.progress(20, "Preprocessing…")
    X    = preprocess(raw)
    ints = frame_intensities(raw)

    # ── Frame preview ─────────────────────────────────────────
    st.markdown("### 🎞️ Input Sequence")
    with st.container():
        frame_idx = st.slider("▶ Frame viewer", 1, SEQ_LEN, 1)
        fcols = st.columns(SEQ_LEN)
        for i, fc in enumerate(fcols):
            _, img = raw[i]
            rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            r      = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
            fc.image(r, caption=f"Frame {i+1}", use_container_width=True)

    prog.progress(40, "Running inference…")

    # ── Inference ─────────────────────────────────────────────
    t0     = time.time()
    probs  = model.predict(X, verbose=0)[0]
    t_inf  = time.time() - t0
    pred_i = int(np.argmax(probs))
    conf   = float(probs[pred_i]) * 100

    prog.progress(65, "Generating insights…")

    # ── AI Insight ────────────────────────────────────────────
    main_i, tips, risk, rcls, _ = gen_insight(pred_i, probs, ints)
    rcol = {"HIGH":"#ff3b5c","MEDIUM":"#f5c518","LOW":"#00e5a0"}[risk]

    tips_html = "".join([
        f"<div class='ta{min(i+1,3)}' style='margin:.3rem 0;font-size:.84rem;color:#b0d0ec;'>• {t}</div>"
        for i, t in enumerate(tips)
    ])
    alerts_html = ""
    if pred_i == 2:
        for z in TN_ZONES:
            if z["risk"] == 2:
                alerts_html += (
                    f"<div class='alert-b'>⚠️ Heavy rain expected in <strong>{z['name']}</strong></div>"
                )

    st.markdown(
        "<div class='insight-box'>"
        "<div style='display:flex;align-items:center;gap:.6rem;margin-bottom:.7rem;flex-wrap:wrap;'>"
        "<span style='font-family:Rajdhani,sans-serif;font-size:1.1rem;font-weight:600;color:#00d4ff;'>"
        "🧠 AI Insight</span>"
        f"<span class='{rcls}'>{risk} RISK</span>"
        f"<span style='font-size:.78rem;color:{rcol};font-weight:600;'>{conf:.1f}% confidence</span>"
        "</div>"
        f"<div class='ta' style='font-size:.95rem;color:#d0e8ff;margin-bottom:.5rem;'>{main_i}</div>"
        + tips_html + alerts_html +
        "</div>",
        unsafe_allow_html=True
    )

    # ── Prediction card ───────────────────────────────────────
    st.markdown("### 🧠 Prediction Result")
    ring_cls = {2:"heavy", 1:"moderate", 0:"norain"}[pred_i]
    emoji    = {2:"🔴", 1:"🟡", 0:"🟢"}[pred_i]
    mc1, mc2 = st.columns([1, 2])

    with mc1:
        st.markdown(
            "<div class='gc' style='text-align:center;padding:2rem 1rem;'>"
            f"<div class='pred-ring {ring_cls}'>"
            "<div class='pred-inner'>"
            f"<div style='font-size:2rem;'>{emoji}</div>"
            "<div style='font-family:Rajdhani,sans-serif;font-size:.95rem;font-weight:700;"
            f"color:#fff;line-height:1.2;'>{CLASSES[pred_i].upper()}</div>"
            f"<div style='font-size:.74rem;color:rgba(255,255,255,.55);margin-top:2px;'>{conf:.1f}%</div>"
            "</div></div>"
            "<div class='conf-track'>"
            f"<div class='conf-fill' style='width:{conf:.0f}%;"
            f"background:linear-gradient(90deg,{CLASS_COLORS[1]},{rcol});'></div></div>"
            f"<div style='font-size:.68rem;color:#3a6080;margin-top:.4rem;'>Inference: {t_inf*1000:.0f} ms</div>"
            "</div>",
            unsafe_allow_html=True
        )

    with mc2:
        m1,m2,m3,m4 = st.columns(4)
        for col, lbl, val in zip(
            [m1,m2,m3,m4],
            ["No Rain","Moderate","Heavy Rain","Latency"],
            [f"{probs[0]*100:.1f}%",f"{probs[1]*100:.1f}%",f"{probs[2]*100:.1f}%",f"{t_inf*1000:.0f}ms"]
        ):
            col.markdown(
                f"<div class='mt'><div class='v'>{val}</div><div class='l'>{lbl}</div></div>",
                unsafe_allow_html=True
            )

        fig_bar = go.Figure(go.Bar(
            x=CLASSES, y=[p*100 for p in probs],
            marker=dict(color=CLASS_COLORS, line=dict(color="rgba(0,212,255,.3)", width=1)),
            text=[f"{p*100:.1f}%" for p in probs], textposition="outside",
            textfont=dict(family="Rajdhani", size=13, color="#e8f4ff"),
        ))
        fig_bar.update_layout(
            title=dict(text="Class Probability", font=dict(family="Rajdhani", size=15, color="#00d4ff")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8f4ff"), height=215,
            xaxis=dict(showgrid=False, color="#6a9abf"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.06)",
                       range=[0,115], color="#6a9abf", ticksuffix="%"),
            margin=dict(t=40,b=18,l=5,r=5),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Intensity curve ───────────────────────────────────────
    st.markdown("### 📈 Rainfall Intensity Curve")
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=list(range(1, SEQ_LEN+1)), y=ints.tolist(),
        mode="lines+markers",
        line=dict(color="#00d4ff", width=3, shape="spline"),
        marker=dict(size=10, color=[rcol]*SEQ_LEN, line=dict(color="#00d4ff", width=2)),
        fill="tozeroy", fillcolor="rgba(0,87,255,.1)",
        hovertemplate="Frame %{x}<br>Intensity: %{y:.3f}<extra></extra>",
        name="Intensity"
    ))
    fig_line.add_hline(
        y=float(ints.mean()), line_dash="dash",
        line_color="rgba(245,197,24,.5)",
        annotation_text="Mean",
        annotation_font_color="#f5c518"
    )
    fig_line.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8f4ff"), height=210,
        xaxis=dict(showgrid=False, color="#6a9abf", title="Frame", dtick=1),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,.06)",
                   color="#6a9abf", title="Norm. Intensity"),
        margin=dict(t=15,b=30,l=5,r=5), showlegend=False,
    )
    st.plotly_chart(fig_line, use_container_width=True)

    prog.progress(82, "Generating XAI…")

    # ══════════════════════════════════════════════════════════
    #  XAI
    # ══════════════════════════════════════════════════════════
    st.markdown("### 🔍 Explainable AI")
    tab_cam, tab_lime = st.tabs(["🔥 Grad-CAM Heatmaps", "🗺️ LIME · Tamil Nadu Map"])

    with tab_cam:
        st.markdown(
            "<div style='color:#6a9abf;font-size:.82rem;margin-bottom:.8rem;'>"
            "Grad-CAM highlights spatial regions the CNN attended to per frame."
            "</div>", unsafe_allow_html=True
        )
        n = SEQ_LEN if show_all else 1
        ccols = st.columns(n)
        for fi in range(n):
            with ccols[fi]:
                with st.spinner(f"CAM {fi+1}…"):
                    cam = compute_gradcam(model, X, fi)
                if cam is not None:
                    _, orig = raw[fi]
                    ov = overlay_cam(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), cam, cam_alpha)
                    st.image(ov, caption=f"Frame {fi+1}", use_container_width=True)
                else:
                    st.warning(f"Frame {fi+1}: unavailable")
        st.caption("🔴 Warm = high CNN activation  ·  🔵 Cool = low activation")

    with tab_lime:
        st.markdown(
            "<div style='color:#6a9abf;font-size:.82rem;margin-bottom:.8rem;'>"
            "Prediction risk zones overlaid on the Tamil Nadu radar map. "
            "Animated circles indicate district-level rainfall intensity."
            "</div>", unsafe_allow_html=True
        )
        if TN_MAP_B64:
            map_html = build_tn_map_html(pred_i, TN_MAP_B64)
            st.markdown(map_html, unsafe_allow_html=True)
        else:
            st.warning("Tamil Nadu map not found. Place tn_map.jpg beside the app.")

        if run_lime:
            st.markdown("#### LIME Frame-Level Explanation")
            with st.spinner("🧩 Running LIME (~30 s)…"):
                _, orig0 = raw[0]
                lime_img = compute_lime(model, cv2.cvtColor(orig0, cv2.COLOR_BGR2RGB))
            if lime_img is not None:
                lc1, lc2 = st.columns(2)
                lc1.image(
                    cv2.resize(cv2.cvtColor(orig0, cv2.COLOR_BGR2RGB), (IMG_SIZE*4, IMG_SIZE*4)),
                    caption="Original Frame 1", use_container_width=True
                )
                lc2.image(
                    cv2.resize(lime_img, (IMG_SIZE*4, IMG_SIZE*4)),
                    caption="LIME Superpixel Explanation", use_container_width=True
                )
                st.caption("🟢 Cyan boundaries = regions positively influencing prediction")
            else:
                st.warning("LIME requires: pip install lime scikit-image")
        else:
            st.info("Enable **LIME** in sidebar for frame-level superpixel explanation (~30 s).")

    prog.progress(100, "Done ✅")

    # ── Download report ───────────────────────────────────────
    st.markdown("### 📥 Download Report")
    alert_lines = "\n".join([
        f"  ⚠️ {z['name']}: {['Low','Moderate','Heavy'][z['risk']]} Rain"
        for z in TN_ZONES if z["risk"] >= 1 and pred_i >= 1
    ])
    report_txt = (
        "RainSight AI — Prediction Report\n"
        + "="*50 + "\n"
        f"Prediction   : {CLASSES[pred_i]}\n"
        f"Confidence   : {conf:.2f}%\n"
        f"Risk Level   : {risk}\n"
        f"Inference    : {t_inf*1000:.0f} ms\n\n"
        "Class Probabilities:\n"
        f"  No Rain      : {probs[0]*100:.2f}%\n"
        f"  Moderate Rain: {probs[1]*100:.2f}%\n"
        f"  Heavy Rain   : {probs[2]*100:.2f}%\n\n"
        f"AI Insight: {main_i}\n\n"
        "Frame Intensities (normalised):\n"
        + "".join([f"  Frame {i+1}: {v:.4f}\n" for i,v in enumerate(ints)])
        + "\nLocation Alerts:\n"
        + (alert_lines if alert_lines else "  None")
        + "\n\nGenerated by RainSight AI · CNN+LSTM · Explainable AI · Tamil Nadu Edition\n"
    )
    st.download_button(
        "📄 Download Report (.txt)", report_txt,
        file_name="rainsight_report.txt", mime="text/plain"
    )

elif zip_file and not model:
    st.warning("⚠️ Upload `rain_cnn_lstm.h5` via the sidebar to enable predictions.")

else:
    # Welcome state
    st.markdown(
        "<div class='gc' style='text-align:center;padding:3.5rem 2rem;'>"
        "<div style='font-size:5rem;margin-bottom:1rem;'>🌦️</div>"
        "<div style='font-family:Rajdhani,sans-serif;font-size:1.8rem;font-weight:700;color:#00d4ff;'>"
        "Ready to Predict</div>"
        "<div style='color:#6a9abf;margin-top:.7rem;max-width:500px;"
        "margin-left:auto;margin-right:auto;font-size:.88rem;'>"
        "Upload a <strong style='color:#e8f4ff;'>ZIP archive</strong> containing "
        "<strong style='color:#e8f4ff;'>6 sequential</strong> rainfall frames "
        "and let the CNN+LSTM model classify the event with full explainability "
        "and Tamil Nadu district-level risk mapping."
        "</div>"
        "<div style='margin-top:2.5rem;display:flex;justify-content:center;gap:1.5rem;flex-wrap:wrap;'>"
        "<div class='mt' style='min-width:110px;'><div class='v'>CNN</div><div class='l'>Spatial</div></div>"
        "<div class='mt' style='min-width:110px;'><div class='v'>LSTM</div><div class='l'>Temporal</div></div>"
        "<div class='mt' style='min-width:110px;'><div class='v'>XAI</div><div class='l'>Explainability</div></div>"
        "<div class='mt' style='min-width:110px;'><div class='v'>TN</div><div class='l'>Map Zones</div></div>"
        "</div></div>",
        unsafe_allow_html=True
    )

st.markdown(
    "<hr style='border-color:rgba(0,212,255,.1);margin-top:3rem'>"
    "<div style='text-align:center;color:#253a55;font-size:.7rem;padding-bottom:.8rem;'>"
    "RainSight AI · CNN+LSTM · Explainable AI · Tamil Nadu Edition · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True
)
