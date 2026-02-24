
import os, sys, json
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from translations              import LANGUAGES, t
from src.data.transforms       import get_val_transforms
from src.models.classifier     import get_classifier
from src.models.segmentation_model import get_segmentation_model
from src.utils.config          import DEVICE, CHECKPOINT_DIR, IMAGE_SIZE

# Page config 
st.set_page_config(
    page_title="Satellite Dump Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  CSS 
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  [data-testid="stAppViewContainer"] {
      background: linear-gradient(160deg, #0a0a1a 0%, #0d1b3e 50%, #0a1628 100%);
  }
  [data-testid="stSidebar"] {
      background: rgba(13,27,62,0.95);
      border-right: 1px solid rgba(100,180,255,0.15);
  }

  /* Tab bar */
  [data-baseweb="tab-list"] {
      gap: 8px;
      background: rgba(255,255,255,0.04);
      border-radius: 12px;
      padding: 6px;
  }
  [data-baseweb="tab"] {
      background: transparent !important;
      color: #a0b8d0 !important;
      border-radius: 8px !important;
      font-weight: 600 !important;
      padding: 8px 18px !important;
  }
  [aria-selected="true"][data-baseweb="tab"] {
      background: linear-gradient(135deg,#667eea,#764ba2) !important;
      color: white !important;
  }

  /* Cards */
  .metric-card {
      background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
      border: 1px solid rgba(102,126,234,0.3);
      border-radius: 14px;
      padding: 20px 12px;
      text-align: center;
  }
  .metric-card h2 { color: #a8edea !important; margin: 0 0 4px; font-size: 1.8em; }
  .metric-card p  { color: #c0d0e0; margin: 0; font-size: 0.85em; }

  .dump-alert {
      background: linear-gradient(135deg,#7b0000,#c0392b);
      border: 1px solid #e74c3c;
      color: white; border-radius: 14px; padding: 22px;
      text-align: center; font-size: 1.4em; font-weight: 700;
      box-shadow: 0 0 30px rgba(231,76,60,0.35);
      animation: pulse 2s infinite;
  }
  @keyframes pulse {
    0%,100% { box-shadow: 0 0 30px rgba(231,76,60,0.35); }
    50%      { box-shadow: 0 0 50px rgba(231,76,60,0.6); }
  }
  .clear-alert {
      background: linear-gradient(135deg,#003d1f,#1a7a40);
      border: 1px solid #27ae60;
      color: white; border-radius: 14px; padding: 22px;
      text-align: center; font-size: 1.4em; font-weight: 700;
      box-shadow: 0 0 30px rgba(39,174,96,0.35);
  }
  .section-header {
      color: #a8edea !important;
      border-bottom: 1px solid rgba(168,237,234,0.2);
      padding-bottom: 6px;
      margin-bottom: 14px;
  }
  .stButton > button {
      background: linear-gradient(135deg,#667eea,#764ba2);
      color: white; border: none; border-radius: 10px;
      padding: 0.65em 1.8em; font-weight: 700; font-size: 1em;
      width: 100%; transition: all 0.2s;
  }
  .stButton > button:hover {
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(102,126,234,0.5);
  }
  div[data-testid="stFileUploader"] {
      background: rgba(255,255,255,0.04);
      border: 1.5px dashed rgba(100,160,255,0.4);
      border-radius: 12px;
      padding: 10px;
  }
  /* Inner dropzone area */
  div[data-testid="stFileUploadDropzone"] {
      background: rgba(13,27,62,0.85) !important;
      border-radius: 10px !important;
  }
  div[data-testid="stFileUploadDropzone"] *,
  div[data-testid="stFileUploadDropzone"] small,
  div[data-testid="stFileUploadDropzone"] span {
      color: #c8dcf0 !important;
  }
  div[data-testid="stFileUploadDropzone"] button {
      background: rgba(102,126,234,0.3) !important;
      color: #ffffff !important;
      border: 1px solid rgba(102,126,234,0.5) !important;
      border-radius: 8px !important;
  }
  .map-info {
      background: rgba(102,126,234,0.12);
      border-left: 3px solid #667eea;
      border-radius: 0 10px 10px 0;
      padding: 12px 16px;
      margin: 8px 0;
      color: #c0d0e0;
      font-size: 0.9em;
  }

</style>
""", unsafe_allow_html=True)

# ── Demo dump site locations (India + global known sites for demo) ───────────
DEMO_SITES = pd.DataFrame({
    "lat":   [28.6139, 19.0760, 12.9716, 17.3850, 22.5726, 25.5941, 23.0225, 26.8467],
    "lon":   [77.2090, 72.8777, 77.5946, 78.4867, 88.3639, 85.1376, 72.5714, 80.9462],
    "city":  ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Kolkata",
               "Ranchi", "Ahmedabad", "Lucknow"],
    "status":["Detected", "Suspected", "Detected", "Confirmed",
               "Suspected", "Detected", "Confirmed", "Suspected"],
    "area":  ["~4.2 ha", "~2.8 ha", "~6.1 ha", "~3.4 ha",
               "~1.9 ha", "~5.5 ha", "~7.2 ha", "~2.1 ha"],
})

NORM_MEAN = np.array([0.485, 0.456, 0.406])
NORM_STD  = np.array([0.229, 0.224, 0.225])


# ── Cached model loader ───────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    clf_path = os.path.join(CHECKPOINT_DIR, "best_classifier.pt")
    seg_path = os.path.join(CHECKPOINT_DIR, "best_segmentation.pt")
    clf = seg = None
    clf_ok = os.path.exists(clf_path)
    seg_ok = os.path.exists(seg_path)
    if clf_ok:
        clf = get_classifier(pretrained=False, freeze_layers=0)
        clf.load_state_dict(torch.load(clf_path, map_location=DEVICE, weights_only=True))
        clf.eval()
    if seg_ok:
        seg = get_segmentation_model()
        seg.load_state_dict(torch.load(seg_path, map_location=DEVICE, weights_only=True))
        seg.eval()
    return clf, seg, clf_ok, seg_ok


@st.cache_data
def load_results_summary():
    path = os.path.join(CHECKPOINT_DIR, "evaluation", "results_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── Inference ─────────────────────────────────────────────────────────────────
def preprocess(pil_image):
    img_np  = np.array(pil_image.convert("RGB"))
    result  = get_val_transforms()(image=img_np)
    tensor  = result["image"].unsqueeze(0).to(DEVICE)
    return tensor, img_np


def run_clf(clf, tensor, threshold):
    with torch.no_grad():
        prob = torch.sigmoid(clf(tensor)).item()
    return prob >= threshold, prob


def run_seg(seg, tensor):
    with torch.no_grad():
        mask = torch.sigmoid(seg(tensor)).squeeze().cpu().numpy()
    return mask


def make_overlay(img_np, mask, thr=0.3):
    img_r = cv2.resize(img_np, IMAGE_SIZE)
    ov    = img_r.copy().astype(np.int32)
    bm    = (mask >= thr).astype(np.int32)
    ov[:,:,0] = np.clip(ov[:,:,0] + bm*130, 0, 255)
    ov[:,:,1] = np.clip(ov[:,:,1] - bm*70,  0, 255)
    ov[:,:,2] = np.clip(ov[:,:,2] - bm*70,  0, 255)
    return cv2.addWeighted(img_r, 0.55, ov.astype(np.uint8), 0.45, 0)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def sidebar(lang):
    with st.sidebar:
        st.markdown(f"<h3 style='color:#a8edea'>{t('about_title', lang)}</h3>",
                    unsafe_allow_html=True)
        st.info(t("about_text", lang))

        st.markdown(f"<h3 style='color:#fed6e3'>{t('model_info', lang)}</h3>",
                    unsafe_allow_html=True)
        st.markdown("""
| | |
|---|---|
| Classifier | ResNet34 |
| Segmentor | U-Net |
| Recall | **94.7%** |
| Dataset | AerialWaste v3 |
""")
        st.markdown("---")
        threshold = st.slider(t("threshold_label", lang),
                              0.10, 0.90, 0.50, 0.05)
        st.caption("Lower → catch more dumps (more false alarms too)")
    return threshold


# MAIN

def main():
    lang_name = st.selectbox(" Language / भाषा / భాష",
                             list(LANGUAGES.keys()), index=0)
    lang = LANGUAGES[lang_name]

    # Header
    st.markdown(f"""
<div style='display:flex;align-items:center;gap:14px;margin-bottom:4px'>
  <span style='font-size:2.5em'>🛰️</span>
  <span style='font-size:2em;font-weight:700;
    background:linear-gradient(90deg,#a8edea,#fed6e3);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent'>
    {t('app_title', lang)}
  </span>
</div>
<p style='color:#7a9cc0;margin-top:0'>{t('app_subtitle', lang)}</p>
""", unsafe_allow_html=True)
    st.divider()

    threshold = sidebar(lang)
    clf, seg, clf_ok, seg_ok = load_models()

    if not clf_ok:
        st.error("Run `src/training/train_classifier.py` first.")
        return

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        f" {t('tab_classify', lang)}",
        f" {t('tab_segment', lang)}",
        f" Dump Map",
        f" {t('tab_metrics', lang)}",
    ])


    # TAB 1 — Classify
    
    with tab1:
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            uploaded = st.file_uploader(t("upload_label", lang),
                                        type=["png","jpg","jpeg","tif"],
                                        key="clf_up")
            go = st.button(t("analyze_btn", lang), key="clf_go")

        if uploaded and go:
            pil = Image.open(uploaded)
            tensor, img_np = preprocess(pil)
            with st.spinner("Analyzing..."):
                is_dump, prob = run_clf(clf, tensor, threshold)

            with c1:
                st.markdown(f"<p class='section-header'>{t('original_img',lang)}</p>",
                            unsafe_allow_html=True)
                st.image(pil, use_container_width=True)

            with c2:
                if is_dump:
                    st.markdown(f'<div class="dump-alert">🚨 {t("result_dump",lang)}</div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="clear-alert">✅ {t("result_no_dump",lang)}</div>',
                                unsafe_allow_html=True)

                st.markdown(f"**{t('confidence',lang)}:** `{prob:.1%}`")
                st.progress(float(prob))

                # Probability doughnut-style bar
                fig, ax = plt.subplots(figsize=(5, 1.8))
                fig.patch.set_facecolor("#0d1b3e")
                ax.set_facecolor("#0d1b3e")
                ax.barh([""], [prob],       color="#e74c3c", height=0.5, label="Dump")
                ax.barh([""], [1-prob], left=[prob], color="#27ae60", height=0.5, label="No Dump")
                ax.axvline(threshold, color="white", ls="--", lw=1.5,
                           label=f"Threshold ({threshold:.0%})")
                ax.set_xlim(0,1); ax.set_xlabel("Probability", color="#a0b8d0")
                ax.tick_params(colors="#a0b8d0"); ax.spines[:].set_color("#1a2a4a")
                ax.legend(fontsize=7, loc="lower right",
                          labelcolor="white", facecolor="#0d1b3e")
                st.pyplot(fig, use_container_width=True)

                # Meta info
                st.markdown(f"""
<div class="map-info">
  <b>Probability:</b> {prob:.4f}<br>
  <b>Threshold:</b> {threshold:.2f}<br>
  <b>Decision:</b> {'DUMP ' if is_dump else 'CLEAN'}
</div>""", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 2 — Segment
    # ══════════════════════════════════════════════════════════════════════
    with tab2:
        if not seg_ok:
            st.warning("Run `src/training/train_segmentation.py` first.")
        else:
            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                up_seg = st.file_uploader(t("upload_label", lang),
                                          type=["png","jpg","jpeg","tif"],
                                          key="seg_up")
                go_seg = st.button(t("analyze_btn", lang), key="seg_go")

            if up_seg and go_seg:
                pil = Image.open(up_seg)
                tensor, img_np = preprocess(pil)
                with st.spinner("Segmenting..."):
                    mask     = run_seg(seg, tensor)
                    overlay  = make_overlay(img_np, mask)
                    coverage = float((mask >= 0.3).mean()) * 100

                with c1:
                    st.markdown(f"<p class='section-header'>{t('original_img',lang)}</p>",
                                unsafe_allow_html=True)
                    st.image(pil, use_container_width=True)

                with c2:
                    st.markdown(f"<p class='section-header'>{t('overlay_img',lang)}</p>",
                                unsafe_allow_html=True)
                    st.image(overlay, use_container_width=True, clamp=True)
                    st.markdown(
                        f"<div class='map-info'>🗑️ <b>{t('coverage',lang)}:</b> "
                        f"<code>{coverage:.1f}%</code> of image area</div>",
                        unsafe_allow_html=True)

                    st.markdown(f"<p class='section-header'>{t('seg_map',lang)}</p>",
                                unsafe_allow_html=True)
                    fig, ax = plt.subplots(figsize=(4,3.2))
                    fig.patch.set_facecolor("#0d1b3e")
                    ax.set_facecolor("#0d1b3e")
                    im = ax.imshow(mask, cmap="YlOrRd", vmin=0, vmax=1)
                    cb = plt.colorbar(im, ax=ax, fraction=0.046)
                    cb.ax.tick_params(colors="#a0b8d0")
                    ax.set_title("Dump Probability Heatmap",
                                 color="#a8edea", fontsize=10)
                    ax.tick_params(colors="#a0b8d0")
                    for sp in ax.spines.values():
                        sp.set_color("#1a2a4a")
                    st.pyplot(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 3 — Dump Map (Google Maps via iframe + st.map)
    # ══════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("""
<p class='section-header' style='font-size:1.1em'>
 Known Illegal Dump Sites — India (Demo Data)
</p>""", unsafe_allow_html=True)

        # Controls row
        col_a, col_b, col_c = st.columns([1, 1, 2])
        with col_a:
            show_confirmed = st.checkbox("Confirmed", value=True)
        with col_b:
            show_suspected = st.checkbox("Suspected", value=True)
        with col_c:
            selected_city = st.selectbox("Focus on city",
                                         ["All"] + list(DEMO_SITES["city"]))

        # Filter sites
        filtered = DEMO_SITES.copy()
        statuses = []
        if show_confirmed: statuses.extend(["Confirmed", "Detected"])
        if show_suspected: statuses.append("Suspected")
        filtered = filtered[filtered["status"].isin(statuses)]
        if selected_city != "All":
            focus = filtered[filtered["city"] == selected_city]
        else:
            focus = filtered

        # ── st.map (built-in OpenStreetMap, no API key needed) ────────────
        if not focus.empty:
            map_data = focus[["lat","lon"]].copy()
            st.map(map_data, zoom=4 if selected_city == "All" else 10,
                   use_container_width=True)
        else:
            st.info("No sites match the selected filters.")

        # ── Google Maps link for each site ────────────────────────────────
        st.markdown("---")
        st.markdown("#### Open in Google Maps")
        cols = st.columns(4)
        for i, row in focus.iterrows():
            gmap_url = (f"https://www.google.com/maps/search/?api=1"
                        f"&query={row['lat']},{row['lon']}")
            col_idx = i % 4
            with cols[col_idx]:
                status_icon = "🔴" if row["status"] in ("Confirmed","Detected") else "🟡"
                st.markdown(f"""
<div class='map-info'>
  {status_icon} <b>{row['city']}</b><br>
  Status: {row['status']}<br>
  Area: {row['area']}<br>
  <a href='{gmap_url}' target='_blank'
     style='color:#a8edea'> Open in Google Maps</a>
</div>""", unsafe_allow_html=True)

        st.divider()

        # ── Upload + auto-add to map ──────────────────────────────────────
        st.markdown("#### ➕ Analyze & Add to Map")
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            up_map = st.file_uploader("Upload image to analyze",
                                      type=["png","jpg","jpeg","tif"],
                                      key="map_up")
        with c2:
            lat_in = st.number_input("Latitude  (where image was taken)",
                                     value=20.5937, format="%.4f")
        with c3:
            lon_in = st.number_input("Longitude",
                                     value=78.9629, format="%.4f")

        go_map = st.button("🔍 Analyze & Pin on Map", key="map_go")

        if up_map and go_map:
            pil    = Image.open(up_map)
            tensor, _ = preprocess(pil)
            with st.spinner("Analyzing..."):
                is_dump, prob = run_clf(clf, tensor, threshold)

            status_label = "Detected" if is_dump else "Clean"
            icon = "🔴" if is_dump else "🟢"
            gmap_url = (f"https://www.google.com/maps/search/?api=1"
                        f"&query={lat_in},{lon_in}")

            st.markdown(f"""
<div class='{'dump-alert' if is_dump else 'clear-alert'}'>
  {icon} Confidence: {prob:.1%} — Location: ({lat_in:.4f}, {lon_in:.4f})
</div>""", unsafe_allow_html=True)

            new_point = pd.DataFrame({"lat": [lat_in], "lon": [lon_in]})
            combined  = pd.concat([map_data, new_point], ignore_index=True) \
                        if not focus.empty else new_point
            st.map(combined, zoom=6, use_container_width=True)

            st.markdown(
                f"[View this location in Google Maps]({gmap_url})",
                unsafe_allow_html=True)

    
    # TAB 4 — Metrics
    
    with tab4:
        st.markdown("<p class='section-header'>Model Performance Metrics</p>",
                    unsafe_allow_html=True)
        results = load_results_summary()

        if results:
            clf_m = results.get("classification", {})
            seg_m = results.get("segmentation",   {})
            c1,c2,c3,c4 = st.columns(4)
            for col, label, val in [
                (c1, "Recall",   clf_m.get("recall",  0)),
                (c2, "F1-Score", clf_m.get("f1",      0)),
                (c3, "ROC-AUC",  clf_m.get("roc_auc", 0)),
                (c4, "Mean IoU", seg_m.get("mean_iou",0)),
            ]:
                with col:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<h2>{val:.3f}</h2><p>{label}</p></div>',
                        unsafe_allow_html=True)
            st.divider()
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("##### Classification")
                st.table(pd.DataFrame({
                    "Metric": ["Accuracy","Precision","Recall","F1","ROC-AUC"],
                    "Value":  [f"{clf_m.get(k,0):.3f}"
                               for k in ["accuracy","precision","recall","f1","roc_auc"]],
                }))
            with col_b:
                st.markdown("##### Segmentation")
                st.table(pd.DataFrame({
                    "Metric": ["Mean IoU","Mean Dice"],
                    "Value":  [f"{seg_m.get(k,0):.3f}"
                               for k in ["mean_iou","mean_dice"]],
                }))

            # Evaluation plots
            eval_dir = os.path.join(CHECKPOINT_DIR, "evaluation")
            cm_p  = os.path.join(eval_dir, "confusion_matrix.png")
            roc_p = os.path.join(eval_dir, "roc_curve.png")
            if os.path.exists(cm_p) and os.path.exists(roc_p):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.image(cm_p, caption="Confusion Matrix")
                with col_b:
                    st.image(roc_p, caption="ROC Curve")
        else:
            st.info("Run `python src/training/evaluate.py` to generate metrics.")

    st.divider()
    st.caption("AerialWaste v3 | PyTorch + Streamlit")


if __name__ == "__main__":
    main()
