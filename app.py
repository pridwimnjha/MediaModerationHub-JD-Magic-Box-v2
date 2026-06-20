
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import easyocr
import difflib
import google.generativeai as genai
import re, json, urllib.request, tempfile, os, io
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── PAGE CONFIG ──────────────────────────────────────────────────
st.set_page_config(
    page_title="JD Magic Box v2 — Media Moderation Hub",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #0d0f14; color: #e8eaf0; }
[data-testid="stSidebar"] { background: #111318 !important; border-right: 1px solid #1e2130; }
[data-testid="stSidebar"] * { color: #c8ccd8 !important; }
.hub-title { font-size: 2rem; font-weight: 700; color: #f97316; letter-spacing: -0.5px; }
.hub-sub   { font-size: 0.82rem; color: #6b7280; font-family: 'JetBrains Mono', monospace; margin-bottom: 20px; }
.mode-badge { display:inline-block; padding:4px 12px; border-radius:20px; font-size:0.75rem; font-weight:700; letter-spacing:1px; margin-bottom:12px; }
.metric-card { background:#161820; border:1px solid #1e2130; border-radius:12px; padding:18px 22px; text-align:center; margin-bottom:8px; }
.metric-value { font-size:2.2rem; font-weight:700; line-height:1; }
.metric-label { font-size:0.75rem; color:#6b7280; margin-top:6px; text-transform:uppercase; letter-spacing:0.8px; }
.rule-section { background:#111318; border-left:3px solid #f97316; padding:10px 14px; border-radius:0 8px 8px 0; margin-bottom:10px; font-size:0.78rem; line-height:1.6; }
.rule-header { font-size:0.72rem; font-weight:700; letter-spacing:1px; text-transform:uppercase; color:#f97316; margin-bottom:6px; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, #f97316, #fb923c) !important; }
.stButton > button { background: linear-gradient(135deg, #f97316, #ea580c) !important; color:white !important; border:none !important; font-weight:600 !important; border-radius:8px !important; }
div[data-testid="stRadio"] label { color: #c8ccd8 !important; }
</style>
""", unsafe_allow_html=True)

# ── CONSTANTS ────────────────────────────────────────────────────
MODE_BLUR   = "🔍 Blur Audit"
MODE_MENU   = "🍽️ Menu Image"
MODE_LTBM   = "🏢 LTBM Full Moderation"
MODE_VIDEO  = "🎬 Video Moderation"

MODE_INFO = {
    MODE_BLUR:  {"color": "#60a5fa", "cols": ["image_url"],                    "needs_name": False},
    MODE_MENU:  {"color": "#34d399", "cols": ["menuUrl","companyname"],          "needs_name": True},
    MODE_LTBM:  {"color": "#f97316", "cols": ["product_url","companyName"],      "needs_name": True},
    MODE_VIDEO: {"color": "#c084fc", "cols": ["video_url","companyName"],        "needs_name": True},
}

# ── OCR ENGINE (cached) ──────────────────────────────────────────
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

# ── CORE HELPERS ─────────────────────────────────────────────────
def calculate_blur_score(img_array):
    try:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape)==3 else img_array
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except:
        return 0.0

def clean_string(text):
    if not text: return ""
    return re.sub(r'[^a-zA-Z0-9\s]', '', str(text).lower()).strip()

def best_ocr_match(ocr_lines, company_name):
    """
    Smart per-line + sliding-window + word-gram matching.
    Returns (best_score, matched_snippet).

    OLD approach: join ALL ocr text into one blob → compare to company name
      Problem: 'Swasth Bhoomi Private Limited' vs a 200-word menu dump
               scores ~0.10 even though the name IS in the image.

    NEW approach:
      Pass 1 — substring / key-word hit on full dump (fast path)
      Pass 2 — each OCR line alone + sliding windows of 2-4 lines
               (brand name may span multiple OCR boxes)
      Pass 3 — word n-gram scan (catches partial / abbreviated names)
      → take the MAX score across all attempts
    """
    c = clean_string(company_name)
    if not c or not ocr_lines: return 0.0, ""
    c_words = c.split()
    best_score = 0.0
    best_match = ""

    # Pass 1: full-dump substring / keyword check
    full_dump = clean_string(" ".join(ocr_lines))
    if c in full_dump:
        return 1.0, company_name
    sig_words = [w for w in c_words if len(w) >= 4]
    if sig_words:
        word_hits = sum(1 for w in sig_words if w in full_dump)
        if word_hits / len(sig_words) >= 0.75:
            sc = word_hits / len(sig_words)
            if sc > best_score:
                best_score = sc
                best_match = f"{word_hits}/{len(sig_words)} key words found in OCR"

    # Pass 2: per-line + sliding windows
    cleaned_lines = [clean_string(l) for l in ocr_lines if clean_string(l)]
    for win in [1, 2, 3, 4]:
        for i in range(max(1, len(cleaned_lines) - win + 1)):
            window = " ".join(cleaned_lines[i:i+win])
            if c in window or window in c:
                return 1.0, " | ".join(ocr_lines[i:i+win])
            sc = difflib.SequenceMatcher(None, window, c).ratio()
            if sc > best_score:
                best_score = sc
                best_match = window

    # Pass 3: word n-gram scan
    all_words = full_dump.split()
    for n in range(1, min(len(c_words) + 1, 6)):
        target = " ".join(c_words[:n])
        for i in range(max(1, len(all_words) - n + 1)):
            gram = " ".join(all_words[i:i+n])
            sc = difflib.SequenceMatcher(None, gram, target).ratio()
            if sc > best_score:
                best_score = sc
                best_match = gram

    return round(best_score, 3), best_match

def calculate_similarity(str1, str2):
    """Blob comparison — kept for backward compat."""
    s1, s2 = clean_string(str1), clean_string(str2)
    if not s1 or not s2: return 0.0
    if s2 in s1 or s1 in s2: return 1.0
    return difflib.SequenceMatcher(None, s1, s2).ratio()

def download_media(url, suffix=".jpg"):
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        data = urllib.request.urlopen(req, timeout=15).read()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(data); tmp.close()
        return tmp.name
    except:
        return None

def extract_frames_from_video(video_path, max_frames=6):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): return [], 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps
    indices = np.linspace(0, max(0, total - 1), min(max_frames, max(1, total)), dtype=int)
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if ret: frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, duration

def numpy_to_jpeg_bytes(arr):
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=85)
    return buf.getvalue()

def infer_vertical(company_name):
    n = company_name.lower()
    if any(w in n for w in ["restaurant","cafe","food","kitchen","dhaba","biryani","pizza","hotel","catering"]): return "Food & Restaurant"
    if any(w in n for w in ["salon","spa","beauty","hair","nails","parlour"]): return "Beauty & Wellness"
    if any(w in n for w in ["hospital","clinic","doctor","health","medical","pharma"]): return "Healthcare"
    if any(w in n for w in ["school","college","academy","institute","coaching"]): return "Education"
    if any(w in n for w in ["construction","interior","architect","builder","real estate"]): return "Construction & Interior"
    if any(w in n for w in ["gym","fitness","yoga","sports"]): return "Fitness & Sports"
    return "Local Indian Business"


# ── GREETING / FESTIVAL DETECTION ────────────────────────────────
FESTIVAL_KEYWORDS = [
    # English
    "happy new year","independence day","republic day","gandhi jayanti",
    "diwali","deepawali","holi","eid","eid mubarak","ramadan","christmas",
    "merry christmas","navratri","navaratri","durga puja","ganesh chaturthi",
    "janmashtami","raksha bandhan","bhai dooj","karwa chauth","onam",
    "pongal","lohri","makar sankranti","basant panchami","ugadi","bihu",
    "shubhkamnaen","shubhkamnayein","badhai","subhkamna",
    "wishing you","best wishes","warm wishes","greetings","congratulations",
    "happy birthday","anniversary","inauguration","grand opening",
    # Hindi transliterated
    "shubhkamnayein","shubhkamna","badhayi","hardik shubhkamna",
    "ki dheron shubhkamnaen","ki shubhkamnaen","mubaarak","mubarak",
    "tyohaar","parv","utsav","mahotsav","jayanti","vardhaapan",
    # Festival banners
    "navratr","chaitra","prabhat","janmotsav","pratishtha",
]

def is_greeting_image(ocr_lines, url=""):
    """Returns (bool, reason) — True if image looks like a festival/greeting banner."""
    full_text = " ".join(ocr_lines).lower()
    url_lower = url.lower()
    for kw in FESTIVAL_KEYWORDS:
        if kw in full_text:
            return True, f"Greeting/festival keyword detected: '{kw}'"
    # URL-based signals (greeting URLs often have these patterns)
    url_signals = ["greeting","greet","wish","festival","occasion","celebrate","banner","poster"]
    for sig in url_signals:
        if sig in url_lower:
            return True, f"URL pattern suggests greeting: '{sig}'"
    return False, ""

# ── DUPLICATE IMAGE DETECTION ─────────────────────────────────────
import hashlib

def image_hash(img_array):
    """Fast perceptual hash — resize to 16x16 grayscale, return 256-bit hash string."""
    try:
        small = cv2.resize(img_array, (16, 16))
        gray  = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if len(small.shape)==3 else small
        return hashlib.md5(gray.tobytes()).hexdigest()
    except:
        return None

# ── TILT DETECTION ────────────────────────────────────────────────
def detect_tilt(img_array, tilt_threshold_deg=10):
    """Returns (is_tilted, angle_deg, reason).
    Uses Hough line transform on edges to estimate dominant rotation angle."""
    try:
        gray  = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape)==3 else img_array
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=80)
        if lines is None or len(lines) < 3:
            return False, 0.0, "Not enough lines detected for tilt analysis"
        angles = []
        for line in lines[:30]:
            rho, theta = line[0]
            angle_deg = np.degrees(theta) - 90
            # Normalise to [-45, 45]
            if angle_deg < -45: angle_deg += 90
            if angle_deg >  45: angle_deg -= 90
            angles.append(angle_deg)
        median_angle = float(np.median(angles))
        if abs(median_angle) >= tilt_threshold_deg:
            return True, round(median_angle, 1), f"Image tilted {round(median_angle,1)}° (threshold ±{tilt_threshold_deg}°)"
        return False, round(median_angle, 1), f"Tilt angle {round(median_angle,1)}° — within tolerance"
    except Exception as e:
        return False, 0.0, f"Tilt check error: {str(e)[:60]}"

# ── IMAGE REJECTION REASONS (Tier-1 pre-checks) ───────────────────
IMAGE_REJECT_REASONS = [
    "Duplicate Image",
    "Unwanted images",
    "Blurred Image / Noise image / Unacceptable image quality",
    "Angular tilt in the images",
    "Copyright image",
    "Mismatch with company name",
    "Link not working",
    "Scanned copy of visiting card / product catalog",
    "Image has objectionable content",
    "Image taken in dark light",
    "Personal photo of the owner",
    "Company business name is not clear",
    "Image not relevant to the establishment",
    "JDRR Certificate Image",
    "Blank image",
    "Company shutter closed",
    "Festival / Greeting banner",
]

VIDEO_REJECT_REASONS = [
    "Duplicate Videos",
    "Company Business Not Clear by video",
    "TV Channel advertisement / contains watermark of other company",
    "Video stretched vertically or Horizontally",
    "Bad quality video shooting / lot of hand shaking",
    "Other Company video uploaded",
    "Objectionable content in video",
    "Video not running properly / Stuck / Blank video",
    "Video quality is not good or blurred video",
]

def check_dark_image(img_array, dark_threshold=40):
    """Returns True if image is too dark."""
    try:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape)==3 else img_array
        mean_brightness = float(np.mean(gray))
        if mean_brightness < dark_threshold:
            return True, f"Image too dark (brightness {int(mean_brightness)} < {dark_threshold})"
        return False, f"Brightness OK ({int(mean_brightness)})"
    except:
        return False, "Brightness check error"

def check_blank_image(img_array, blank_threshold=5):
    """Returns True if image is nearly blank/white."""
    try:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape)==3 else img_array
        std_dev = float(np.std(gray))
        if std_dev < blank_threshold:
            return True, f"Image appears blank (std dev {std_dev:.1f})"
        return False, ""
    except:
        return False, ""

# ── TIER RUNNERS ─────────────────────────────────────────────────

def run_blur_only(img_array, blur_threshold):
    """Mode 1: just check blur, nothing else"""
    blur = calculate_blur_score(img_array)
    if blur < blur_threshold:
        return "BLUR", blur, f"Blurry (score {int(blur)} < threshold {blur_threshold})"
    return "NOT BLUR", blur, f"Sharp (score {int(blur)} ≥ threshold {blur_threshold})"

def run_tier1_image(img_array, company_name, reader, blur_threshold, sim_threshold,
                    seen_hashes=None, url="", tilt_threshold=12):
    """Tier-1 image pipeline with smart per-line OCR matching + pre-checks."""
    # ── Pre-check 1: Blank image ──────────────────────────────────
    is_blank, blank_reason = check_blank_image(img_array)
    if is_blank:
        return "NO GO", 0.0, 0.0, "", f"Blank image — {blank_reason}"

    # ── Pre-check 2: Dark image ───────────────────────────────────
    is_dark, dark_reason = check_dark_image(img_array)
    if is_dark:
        return "NO GO", 0.0, 0.0, "", f"Image taken in dark light — {dark_reason}"

    # ── Pre-check 3: Duplicate detection ─────────────────────────
    if seen_hashes is not None:
        h = image_hash(img_array)
        if h and h in seen_hashes:
            return "NO GO", 0.0, 0.0, "", f"Duplicate Image — identical to a previously processed image"
        if h:
            seen_hashes.add(h)

    # ── Pre-check 4: Tilt detection ───────────────────────────────
    is_tilted, tilt_angle, tilt_reason = detect_tilt(img_array, tilt_threshold)
    if is_tilted:
        return "NO GO", 0.0, 0.0, "", f"Angular tilt in the images — {tilt_reason}"

    blur = calculate_blur_score(img_array)
    if blur < blur_threshold:
        return "NO GO", 0.0, blur, "", f"Blurry image (score {int(blur)} < {blur_threshold})"
    h, w = img_array.shape[:2]
    if h < 200 or w < 200:
        return "NO GO", 0.0, blur, "", f"Image too small ({w}x{h}px)"

    # EasyOCR returns per-detection results — keep them as LINES, not one blob
    ocr_results = reader.readtext(img_array, detail=0)  # list of strings, one per detected region
    ocr_text_display = " | ".join(ocr_results).strip()

    if not ocr_results:
        # No text detected at all — go straight to Gemini
        return "ESCALATE", 0.0, blur, "[No text detected]", "No OCR text found — escalating to AI vision"

    # Smart match: per-line + sliding window + word n-gram

    # ── Pre-check 5: Festival / Greeting banner ─────────────────────
    is_greeting, greet_reason = is_greeting_image(ocr_results, url=url)
    if is_greeting:
        return "NO GO", 0.0, blur, " | ".join(ocr_results[:5]), f"Festival / Greeting banner — {greet_reason}"

    score, matched_snippet = best_ocr_match(ocr_results, company_name)

    if score >= sim_threshold:
        return ("GO", round(score, 3), blur, ocr_text_display,
                f"Brand matched via OCR ({int(score*100)}%) — snippet: '{matched_snippet}'")
    return ("ESCALATE", round(score, 3), blur, ocr_text_display,
            f"OCR ran ({len(ocr_results)} regions), best match {int(score*100)}% on '{matched_snippet}' — escalating to AI")

def run_tier1_video(frames, duration, company_name, reader, blur_threshold, sim_threshold):
    """Tier-1 video pipeline with smart per-line OCR matching."""
    if duration < 10.0:
        return "NO GO", 0.0, 0.0, "", f"Too short ({round(duration,1)}s, minimum 10s)"
    if duration > 600.0:
        return "NO GO", 0.0, 0.0, "", f"Too long ({round(duration,1)}s, maximum 600s)"
    if not frames:
        return "NO GO", 0.0, 0.0, "", "Could not extract frames"
    mid = frames[len(frames)//2]
    blur = calculate_blur_score(mid)
    if blur < blur_threshold:
        return "NO GO", 0.0, blur, "", f"Video frames blurry (score {int(blur)})"

    # Collect all OCR lines across all frames, deduplicated
    all_lines = []
    seen = set()
    for f in frames:
        for t in reader.readtext(f, detail=0):
            t = t.strip()
            if t and t.lower() not in seen:
                all_lines.append(t)
                seen.add(t.lower())
    ocr_text_display = " | ".join(all_lines)

    if not all_lines:
        return "ESCALATE", 0.0, blur, "[No text detected]", "No OCR text in any frame — escalating to AI vision"

    # Smart match across all collected lines
    score, matched_snippet = best_ocr_match(all_lines, company_name)

    if score >= sim_threshold:
        return ("GO", round(score, 3), blur, ocr_text_display,
                f"Brand matched in video OCR ({int(score*100)}%) — snippet: '{matched_snippet}'")
    return ("ESCALATE", round(score, 3), blur, ocr_text_display,
            f"OCR ran ({len(all_lines)} unique lines), best match {int(score*100)}% — escalating to AI")

def run_tier2_gemini(model, frames_list, company_name, ocr_text, is_video):
    vertical = infer_vertical(company_name)
    media_type = "video frame" if is_video else "image"
    prompt = f"""You are a senior content moderator for Justdial (India's largest local business directory).

Business Name: "{company_name}"
Business Vertical: {vertical}
OCR Text Found: "{ocr_text if ocr_text else 'No text detected'}"
Media Type: {media_type}

APPROVE (GO) if: high quality, clearly relevant to this business vertical, shows products/services/interiors/staff/menus/storefront.

REJECT (NO GO) for images if any of these apply:
- Duplicate Image, Unwanted images, Blurred/Noisy/Unacceptable quality
- Angular tilt in the image
- Copyright image or competitor watermark
- Mismatch with company name (e.g. greeting banner for a school instead of school photos)
- Festival/Greeting banners (Diwali, Holi, Navratri, Independence Day, Eid, Christmas, etc.)
- Scanned visiting card or product catalog
- Objectionable content, Personal photo of the owner unrelated to business
- Company business name not clear, Image not relevant to the establishment
- JDRR Certificate Image, Blank image, Company shutter closed, Dark/poorly lit image

REJECT (NO GO) for videos if any of these apply:
- Duplicate video, Company not identifiable
- TV channel advertisement or competitor watermark
- Vertically/horizontally stretched video
- Shaky/bad quality shooting, Blank or non-playing video
- Objectionable content

ESCALATE (MANUAL INTERVENTION) only if genuinely uncertain. Keep this under 10%.

Reply ONLY with valid JSON, no markdown:
{{"decision": "GO", "reasoning": "one sentence", "confidence": 0.85}}

decision must be exactly: GO or NO GO or MANUAL INTERVENTION"""
    try:
        parts = [prompt]
        for img_arr in frames_list[:3]:
            pil_img = Image.fromarray(img_arr.astype('uint8'))
            parts.append(pil_img)
        response = model.generate_content(
            parts,
            generation_config=genai.types.GenerationConfig(temperature=0.1)
        )
        clean = re.search(r'\{.*?\}', response.text, re.DOTALL)
        if not clean: return "MANUAL INTERVENTION", "Gemini response format error"
        parsed = json.loads(clean.group())
        decision = parsed.get("decision", "MANUAL INTERVENTION").upper().strip()
        if decision not in {"GO", "NO GO", "MANUAL INTERVENTION"}:
            if "NO" in decision: decision = "NO GO"
            elif "GO" in decision: decision = "GO"
            else: decision = "MANUAL INTERVENTION"
        return decision, parsed.get("reasoning", "AI assessed content")
    except Exception as e:
        return "MANUAL INTERVENTION", f"AI error: {str(e)[:80]}"

# ── COLUMN DETECTION ─────────────────────────────────────────────
URL_ALIASES  = ["image_url","menuUrl","product_url","video_url","url","imageUrl","Image_URL"]
NAME_ALIASES = ["company_name","companyName","companyname","Company Name","name","Name"]

def find_col(df, aliases):
    for a in aliases:
        if a in df.columns: return a
    return None

def detect_columns(df, mode):
    """Return (url_col, name_col) for the given mode using df column names."""
    # mode-specific url columns first, then generic fallbacks
    if mode == MODE_BLUR:
        url_col = find_col(df, ["image_url","imageUrl","Image_URL","url"])
        return url_col, None
    elif mode == MODE_MENU:
        url_col  = find_col(df, ["menuUrl","menu_url","image_url","url"])
        name_col = find_col(df, ["companyname","company_name","companyName","Company Name","name"])
        return url_col, name_col
    elif mode == MODE_LTBM:
        url_col  = find_col(df, ["product_url","image_url","url"])
        name_col = find_col(df, ["companyName","company_name","companyname","Company Name","name"])
        return url_col, name_col
    elif mode == MODE_VIDEO:
        url_col  = find_col(df, ["video_url","videoUrl","url"])
        name_col = find_col(df, ["companyName","company_name","companyname","Company Name","name"])
        return url_col, name_col
    return None, None

# ── VISUALIZATION HELPERS ─────────────────────────────────────────
BG = '#161820'
FG = '#c8ccd8'
ACCENT = '#f97316'

def dark_fig(w=6, h=4):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=BG)
    ax.set_facecolor(BG)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.tick_params(colors='#6b7280')
    return fig, ax

def plot_decision_donut(g_c, n_c, m_c):
    fig, ax = dark_fig(5, 5)
    labels = ['GO', 'NO GO', 'Manual']
    sizes  = [g_c, n_c, m_c]
    colors = ['#34d399', '#f87171', '#fb923c']
    valid  = [(l,s,c) for l,s,c in zip(labels,sizes,colors) if s > 0]
    if not valid: return fig
    vl, vs, vc = zip(*valid)
    wedges, texts, autos = ax.pie(
        vs, labels=vl, autopct='%1.1f%%', colors=vc, startangle=90,
        textprops={'color': FG, 'fontsize': 10},
        wedgeprops=dict(width=0.5, edgecolor='#0d0f14', linewidth=2))
    for a in autos: a.set_color('white'); a.set_fontweight('bold')
    ax.axis('equal')
    ax.set_title('Decision Distribution', color=FG, pad=14, fontsize=11)
    return fig

def plot_blur_histogram(scores, threshold, label="Blur Score"):
    fig, ax = dark_fig(7, 3)
    clean = pd.to_numeric(scores, errors='coerce').dropna()
    if len(clean) < 2:
        ax.text(0.5, 0.5, 'Not enough data', color=FG, ha='center', va='center', transform=ax.transAxes)
        return fig
    ax.hist(clean, bins=30, color='#60a5fa', alpha=0.85, edgecolor='#0d0f14')
    ax.axvline(threshold, color=ACCENT, linestyle='--', linewidth=2, label=f'Threshold ({threshold})')
    ax.legend(labelcolor=FG, facecolor=BG, edgecolor='#1e2130')
    ax.set_xlabel(label, color=FG)
    ax.set_ylabel('Count', color=FG)
    ax.set_title('Blur Score Distribution', color=FG, fontsize=11)
    return fig

def plot_blur_tag_bar(tag_counts):
    fig, ax = dark_fig(5, 3)
    colors = ['#34d399' if 'NOT' in t.upper() or 'SHARP' in t.upper() else '#f87171' for t in tag_counts.index]
    bars = ax.bar(tag_counts.index, tag_counts.values, color=colors, edgecolor='#0d0f14', linewidth=1.5)
    for bar, v in zip(bars, tag_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, str(v), ha='center', color=FG, fontsize=10, fontweight='bold')
    ax.set_ylabel('Count', color=FG)
    ax.set_title('Blur / Not-Blur Breakdown', color=FG, fontsize=11)
    ax.tick_params(colors='#6b7280')
    return fig

def plot_similarity_histogram(scores, sim_threshold):
    fig, ax = dark_fig(12, 2.5)
    clean = pd.to_numeric(scores, errors='coerce').dropna()
    if len(clean) < 2:
        ax.text(0.5, 0.5, 'Not enough data', color=FG, ha='center', va='center', transform=ax.transAxes)
        return fig
    ax.hist(clean, bins=30, color='#60a5fa', alpha=0.85, edgecolor='#0d0f14')
    ax.axvline(sim_threshold, color=ACCENT, linestyle='--', linewidth=2, label=f'Threshold ({sim_threshold})')
    ax.legend(labelcolor=FG, facecolor=BG, edgecolor='#1e2130')
    ax.set_xlabel('Similarity Score', color=FG)
    ax.set_ylabel('Count', color=FG)
    ax.set_title('OCR Similarity Score Distribution', color=FG, fontsize=11)
    return fig

def plot_tier_breakdown(tier_series):
    fig, ax = dark_fig(6, 4)
    counts = tier_series.value_counts()
    palette = ['#60a5fa','#c084fc','#f87171','#6b7280'][:len(counts)]
    bars = ax.barh(range(len(counts)), counts.values, color=palette, edgecolor='#0d0f14')
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels(counts.index, color=FG, fontsize=8)
    ax.set_xlabel('Count', color=FG)
    ax.set_title('Processing Tier Breakdown', color=FG, fontsize=11)
    for i, v in enumerate(counts.values):
        ax.text(v + 0.3, i, str(v), color=FG, va='center', fontsize=9)
    return fig

def plot_blur_vs_score_scatter(blur_col, sim_col, tag_col):
    """Scatter: blur score vs similarity score, colored by tag"""
    fig, ax = dark_fig(7, 4)
    color_map = {'GO': '#34d399', 'NO GO': '#f87171', 'MANUAL INTERVENTION': '#fb923c'}
    for tag, group in pd.DataFrame({'blur': pd.to_numeric(blur_col, errors='coerce'),
                                     'sim':  pd.to_numeric(sim_col, errors='coerce'),
                                     'tag':  tag_col}).groupby('tag'):
        ax.scatter(group['blur'], group['sim'], label=tag,
                   c=color_map.get(tag, '#6b7280'), alpha=0.7, s=25, edgecolors='none')
    ax.set_xlabel('Blur Score', color=FG); ax.set_ylabel('Similarity Score', color=FG)
    ax.set_title('Blur vs Similarity (colored by tag)', color=FG, fontsize=11)
    ax.legend(labelcolor=FG, facecolor=BG, edgecolor='#1e2130', fontsize=8)
    return fig

def plot_top_companies(name_col_series, tag_col_series, top_n=10):
    """Horizontal bar of top companies by image count"""
    fig, ax = dark_fig(7, max(3, top_n*0.4))
    counts = name_col_series.value_counts().head(top_n)
    ax.barh(counts.index[::-1], counts.values[::-1], color='#60a5fa', edgecolor='#0d0f14')
    ax.set_xlabel('Row Count', color=FG)
    ax.set_title(f'Top {top_n} Companies by Row Count', color=FG, fontsize=11)
    ax.tick_params(colors='#6b7280')
    return fig

# ── SIDEBAR ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Task Mode")
    mode = st.radio(
        "Select what you're processing:",
        [MODE_BLUR, MODE_MENU, MODE_LTBM, MODE_VIDEO],
        index=2,
        help="Choose the pipeline that matches your input file"
    )
    st.markdown("---")

    if mode != MODE_BLUR:
        st.markdown("### ⚙️ Configuration")
        # Load from env (HuggingFace/Streamlit Cloud secret), fallback to sidebar input
        _env_key = os.environ.get("GEMINI_API_KEY", "")
        if _env_key:
            gemini_key = _env_key
            st.success("🔑 Gemini API key loaded from environment", icon="✅")
        else:
            gemini_key = st.text_input(
                "Gemini API Key (local use only):",
                type="password",
                help="Set GEMINI_API_KEY env variable on HuggingFace/Streamlit Cloud instead of pasting here."
            )
        col_a, col_b = st.columns(2)
        with col_a:
            blur_threshold = st.number_input("Blur Threshold", min_value=10, max_value=500, value=100)
        with col_b:
            sim_threshold = st.slider("OCR Match (Tier-1 pass threshold)", 0.0, 1.0, 0.65, 0.05)
    else:
        gemini_key = ""
        blur_threshold = st.number_input("Blur Threshold", min_value=10, max_value=500, value=100)
        sim_threshold = 0.65

    st.markdown("---")

    # Mode-specific rulebook
    if mode == MODE_BLUR:
        st.markdown("""
        <div class="rule-section">
        <div class="rule-header">🔍 Blur Audit</div>
        Input column: <b>image_url</b><br>
        Method: Laplacian variance<br>
        Output: BLUR / NOT BLUR + score<br>
        No OCR or Gemini needed
        </div>
        """, unsafe_allow_html=True)
    elif mode == MODE_MENU:
        st.markdown("""
        <div class="rule-section">
        <div class="rule-header">🍽️ Menu Image Rules</div>
        Input cols: <b>menuUrl</b>, <b>companyname</b><br>
        Full Tier-1 OCR + Tier-2 Gemini pipeline<br>
        Checks blur, resolution, brand name match<br>
        Output: GO / NO GO / MANUAL INTERVENTION
        </div>
        """, unsafe_allow_html=True)
    elif mode == MODE_LTBM:
        st.markdown("""
        <div class="rule-section">
        <div class="rule-header">🏢 LTBM Moderation</div>
        Input cols: <b>product_url</b>, <b>companyName</b><br>
        Tier-1: OCR Guard → Tier-2: Gemini AI<br>
        Tier-3: Manual Intervention (target &lt;10%)<br>
        Output: GO / NO GO / MANUAL INTERVENTION
        </div>
        """, unsafe_allow_html=True)
    elif mode == MODE_VIDEO:
        st.markdown("""
        <div class="rule-section">
        <div class="rule-header">🎬 Video Rules</div>
        Input cols: <b>video_url</b>, <b>companyName</b><br>
        Format: MP4 only<br>
        Duration: 10s – 10 min<br>
        Extracts 6 frames for blur + OCR<br>
        Output: GO / NO GO / MANUAL INTERVENTION
        </div>
        """, unsafe_allow_html=True)

# ── MAIN PANEL ───────────────────────────────────────────────────
st.markdown('<div class="hub-title">🛡️ JD Magic Box v2 — Media Moderation Hub</div>', unsafe_allow_html=True)

MODE_SUBTITLES = {
    MODE_BLUR:  "Mode: Blur Audit Only — Laplacian variance check",
    MODE_MENU:  "Mode: Menu Image — Tier-1 OCR + Tier-2 Gemini",
    MODE_LTBM:  "Mode: LTBM Full Moderation — Tier-1 OCR → Tier-2 Gemini → Tier-3 Manual",
    MODE_VIDEO: "Mode: Video Moderation — Frame extraction + OCR + Gemini",
}
st.markdown(f'<div class="hub-sub">{MODE_SUBTITLES[mode]}</div>', unsafe_allow_html=True)

# File upload labels
UPLOAD_HINTS = {
    MODE_BLUR:  "Must have: image_url",
    MODE_MENU:  "Must have: menuUrl, companyname",
    MODE_LTBM:  "Must have: product_url, companyName",
    MODE_VIDEO: "Must have: video_url, companyName",
}
uploaded_sheet = st.file_uploader(
    f"📂 Upload Excel / CSV file — {UPLOAD_HINTS[mode]}",
    type=["xlsx","csv"]
)

if uploaded_sheet:
    df = pd.read_csv(uploaded_sheet) if uploaded_sheet.name.endswith('.csv') else pd.read_excel(uploaded_sheet)
    # Strip whitespace from column names
    df.columns = [c.strip() for c in df.columns]
    # Normalize common column name variants to canonical names
    COL_NORMALIZER = {
        # URL columns
        "imageurl": "image_url", "imageUrl": "image_url",
        "menuurl": "menuUrl", "menu_url": "menuUrl",
        "producturl": "product_url", "product_Url": "product_url",
        "videourl": "video_url", "videoUrl": "video_url",
        # Company name columns
        "companyname": "companyname", "companyName": "companyname",
        "company_name": "companyname", "Company Name": "companyname",
        "Company_Name": "companyname", "COMPANYNAME": "companyname",
        "Name": "companyname", "name": "companyname",
    }
    df.rename(columns={c: COL_NORMALIZER[c] for c in df.columns if c in COL_NORMALIZER}, inplace=True)

    # ── CRITICAL: Convert ALL columns to plain Python object dtype ──────────
    # Uploaded Excel/CSV files may use Arrow-backed string dtype (pandas 3+)
    # which rejects float writes even after pd.array(object) init.
    # We use a separate results dict and assign whole columns at the end.
    for col in df.columns:
        try:
            df[col] = df[col].astype(object)
        except Exception:
            pass
    # Results collector — avoids all df.at dtype issues
    _results = {}
    _seen_hashes = set()  # for duplicate image detection

    url_col, name_col = detect_columns(df, mode)
    needs_name = MODE_INFO[mode]["needs_name"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", f"{len(df):,}")
    c2.metric("URL Column", url_col or "Not found")
    c3.metric("Name Column", name_col or ("N/A" if not needs_name else "Not found"))

    col_error = (not url_col) or (needs_name and not name_col)
    if col_error:
        missing = []
        if not url_col:  missing.append("URL column")
        if needs_name and not name_col: missing.append("Name column")
        st.error(f"❌ Could not find: {', '.join(missing)}. Expected: {UPLOAD_HINTS[mode]}. "
                 f"Detected columns: {list(df.columns)}")
    else:
        with st.expander("👁️ Preview first 5 rows"):
            st.dataframe(df.head(), use_container_width=True)

        st.markdown("---")
        btn_label = {
            MODE_BLUR:  "🔍 Run Blur Audit",
            MODE_MENU:  "🚀 Run Menu Moderation",
            MODE_LTBM:  "🚀 Execute Full LTBM Pipeline",
            MODE_VIDEO: "🎬 Run Video Moderation",
        }[mode]

        if st.button(btn_label):
            reader = None
            gemini_active = False
            model = None

            if mode != MODE_BLUR:
                reader = load_ocr()
                if gemini_key:
                    try:
                        genai.configure(api_key=gemini_key)
                        model = genai.GenerativeModel('gemini-2.5-flash')
                        gemini_active = True
                        st.success("✅ Gemini Tier-2 active")
                    except Exception as e:
                        st.warning(f"⚠️ Gemini setup failed: {e}")
                else:
                    st.info("ℹ️ No Gemini key — unresolved items go to Manual Intervention")

            # ── Detect pre-existing blur columns (Blur Audit mode) ────
            existing_score_col = next((c for c in ["blur_score","Blur_Score","blurScore"] if c in df.columns), None)
            existing_tag_col   = next((c for c in ["blur_tag","Blur_Tag","blurTag"]     if c in df.columns), None)

            if mode == MODE_BLUR and existing_score_col:
                st.info(f"📋 Found existing blur scores in column '{existing_score_col}' — "
                        f"using 3-tier verification pipeline (no re-download for confident cases).")

            # Init output columns — always force object dtype so floats/strings
            # can both be written without pandas dtype mismatch errors
            if mode == MODE_BLUR:
                for col in ["System_Blur_Score","Audit_Tag","Tier_Used","Reasoning"]:
                    df[col] = pd.array([""] * len(df), dtype=object)
                g_c = n_c = m_c = 0
            else:
                for col in ["Blur_Score","OCR_Text","Similarity_Score","Duration_Sec",
                            "Final_Tag","Tier_Used","Reasoning"]:
                    df[col] = pd.array([""] * len(df), dtype=object)
                g_c = n_c = m_c = 0

            prog = st.progress(0)
            status = st.empty()
            total = len(df)
            temp_files = []

            for idx, row in df.iterrows():
                status.markdown(f"**Processing {idx+1}/{total}** — {int(((idx+1)/total)*100)}% complete")
                prog.progress((idx + 1) / total)

                url = str(row[url_col]).strip()
                company_name = str(row[name_col]).strip() if name_col else ""

                # ── BLUR AUDIT: 3-tier using pre-existing scores ──────────
                if mode == MODE_BLUR:
                    pre_score = None
                    pre_tag   = None
                    if existing_score_col:
                        try: pre_score = float(row[existing_score_col])
                        except: pass
                    if existing_tag_col:
                        pre_tag = str(row[existing_tag_col]).strip().lower()

                    # TIER 1: pre-filled score exists and is clearly conclusive
                    if pre_score is not None:
                        confident_blur    = pre_score < (blur_threshold * 0.6)   # very blurry
                        confident_sharp   = pre_score > (blur_threshold * 1.5)   # very sharp
                        _results.setdefault(idx, {})["System_Blur_Score"] = float(round(pre_score, 1))

                        if confident_sharp:
                            _results.setdefault(idx, {})["Audit_Tag"] = "NOT BLUR"
                            _results.setdefault(idx, {})["Tier_Used"] = "Tier-1 (Pre-filled Score — Confident Sharp)"
                            _results.setdefault(idx, {})["Reasoning"] = f"Pre-filled score {round(pre_score,1)} well above threshold {blur_threshold} — auto-passed"
                            g_c += 1
                            continue
                        elif confident_blur:
                            _results.setdefault(idx, {})["Audit_Tag"] = "BLUR"
                            _results.setdefault(idx, {})["Tier_Used"] = "Tier-1 (Pre-filled Score — Confident Blur)"
                            _results.setdefault(idx, {})["Reasoning"] = f"Pre-filled score {round(pre_score,1)} well below threshold {blur_threshold} — auto-rejected"
                            n_c += 1
                            continue
                        # else: score is near-threshold — escalate to Tier-2 re-verify

                    # TIER 2: borderline or no pre-score → download and re-compute
                    local_path = download_media(url, ".jpg")
                    if not local_path:
                        _results.setdefault(idx, {})["Audit_Tag"] = "MANUAL INTERVENTION"
                        _results.setdefault(idx, {})["Tier_Used"] = "Tier-3 (Download Failed)"
                        _results.setdefault(idx, {})["Reasoning"] = "Could not download for re-verification"
                        m_c += 1
                        continue
                    temp_files.append(local_path)
                    raw = cv2.imread(local_path)
                    if raw is None:
                        _results.setdefault(idx, {})["Audit_Tag"] = "MANUAL INTERVENTION"
                        _results.setdefault(idx, {})["Tier_Used"] = "Tier-3 (Decode Error)"
                        _results.setdefault(idx, {})["Reasoning"] = "Could not decode image for re-verification"
                        m_c += 1
                        continue
                    img_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                    recomputed = calculate_blur_score(img_rgb)
                    _results.setdefault(idx, {})["System_Blur_Score"] = float(round(recomputed, 1))

                    # If both old score and new score agree → confident
                    if recomputed >= blur_threshold:
                        if pre_score is None or pre_score >= blur_threshold * 0.8:
                            _results.setdefault(idx, {})["Audit_Tag"] = "NOT BLUR"
                            _results.setdefault(idx, {})["Tier_Used"] = "Tier-2 (Re-verified — Sharp)"
                            _results.setdefault(idx, {})["Reasoning"] = str(f"Re-verified score {round(recomputed,1)} ≥ threshold {blur_threshold}")
                            g_c += 1
                        else:
                            # scores disagree → human needed
                            _results.setdefault(idx, {})["Audit_Tag"] = "MANUAL INTERVENTION"
                            _results.setdefault(idx, {})["Tier_Used"] = "Tier-3 (Score Conflict)"
                            _results.setdefault(idx, {})["Reasoning"] = str(f"Pre-filled {round(pre_score,1)} vs re-computed {round(recomputed,1)} — scores conflict")
                            m_c += 1
                    elif recomputed < blur_threshold:
                        _results.setdefault(idx, {})["Audit_Tag"] = "BLUR"
                        _results.setdefault(idx, {})["Tier_Used"] = "Tier-2 (Re-verified — Blurry)"
                        _results.setdefault(idx, {})["Reasoning"] = str(f"Re-verified score {round(recomputed,1)} < threshold {blur_threshold}")
                        n_c += 1
                    continue

                # ── NON-BLUR MODES: download as before ───────────────────
                suffix = ".mp4" if mode == MODE_VIDEO else ".jpg"
                local_path = download_media(url, suffix)

                if not local_path:
                    _results.setdefault(idx, {})["Final_Tag"] = "MANUAL INTERVENTION"
                    _results.setdefault(idx, {})["Tier_Used"] = "Pre-Tier (Download Failed)"
                    _results.setdefault(idx, {})["Reasoning"] = "Could not download media from URL"
                    m_c += 1
                    continue
                temp_files.append(local_path)

                # ── VIDEO ────────────────────────────────────────────────
                if mode == MODE_VIDEO:
                    frames, duration = extract_frames_from_video(local_path, max_frames=6)
                    _results.setdefault(idx, {})["Duration_Sec"] = float(round(duration, 2))
                    tag, score, blur, ocr_text, reason = run_tier1_video(
                        frames, duration, company_name, reader, blur_threshold, sim_threshold)
                else:
                    # MENU or LTBM (image)
                    raw = cv2.imread(local_path)
                    if raw is None:
                        _results.setdefault(idx, {})["Final_Tag"] = "MANUAL INTERVENTION"
                        _results.setdefault(idx, {})["Tier_Used"] = "Pre-Tier (Read Error)"
                        _results.setdefault(idx, {})["Reasoning"] = "Could not decode image file"
                        m_c += 1
                        continue
                    frames = [cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)]
                    tag, score, blur, ocr_text, reason = run_tier1_image(
                        frames[0], company_name, reader, blur_threshold, sim_threshold,
                        seen_hashes=_seen_hashes, url=str(row.get(url_col, "")))

                _results.setdefault(idx, {})["Blur_Score"] = float(round(blur, 1))
                _results.setdefault(idx, {})["OCR_Text"] = ocr_text[:200]
                _results.setdefault(idx, {})["Similarity_Score"] = float(score) if score != "" else ""

                if tag != "ESCALATE":
                    _results.setdefault(idx, {})["Final_Tag"] = str(tag)
                    _results.setdefault(idx, {})["Tier_Used"] = "Tier-1 (OCR Guard)"
                    _results.setdefault(idx, {})["Reasoning"] = str(reason)
                    if tag == "GO": g_c += 1
                    else: n_c += 1
                    continue

                if gemini_active and frames:
                    t2_tag, t2_reason = run_tier2_gemini(model, frames, company_name, ocr_text, mode==MODE_VIDEO)
                    _results.setdefault(idx, {})["Final_Tag"] = str(t2_tag)
                    _results.setdefault(idx, {})["Tier_Used"] = "Tier-2 (Gemini AI)"
                    _results.setdefault(idx, {})["Reasoning"] = str(t2_reason)
                    if t2_tag == "GO": g_c += 1
                    elif t2_tag == "NO GO": n_c += 1
                    else: m_c += 1
                else:
                    _results.setdefault(idx, {})["Final_Tag"] = "MANUAL INTERVENTION"
                    _results.setdefault(idx, {})["Tier_Used"] = "Tier-3 (Manual)"
                    _results.setdefault(idx, {})["Reasoning"] = str(reason + " | No Gemini key")
                    m_c += 1

            for f in temp_files:
                try: os.unlink(f)
                except: pass

            # ── Apply collected results back to df as plain object columns ──
            # This avoids ALL Arrow dtype issues from df.at row-by-row writes
            if _results:
                result_df = pd.DataFrame.from_dict(_results, orient='index')
                for col in result_df.columns:
                    df[col] = df.index.map(lambda i: result_df.at[i, col] if i in result_df.index else "")
                    df[col] = df[col].astype(object)

            status.markdown("✅ **Batch complete!**")
            prog.progress(1.0)
            st.session_state['results'] = df.copy()
            st.session_state['done']    = True
            st.session_state['counts']  = (g_c, n_c, m_c)
            st.session_state['mode']    = mode

# ── RESULTS ──────────────────────────────────────────────────────
if st.session_state.get('done'):
    res     = st.session_state['results']
    g_c, n_c, m_c = st.session_state['counts']
    cur_mode = st.session_state.get('mode', MODE_LTBM)
    total   = len(res)

    st.markdown("---")
    st.markdown("### 📊 Results Dashboard")

    # ── BLUR ONLY RESULTS ────────────────────────────────────────
    if cur_mode == MODE_BLUR:
        mi_c   = (res["Audit_Tag"] == "MANUAL INTERVENTION").sum() if "Audit_Tag" in res.columns else m_c
        nb_c   = (res["Audit_Tag"] == "NOT BLUR").sum()             if "Audit_Tag" in res.columns else g_c
        bl_c   = (res["Audit_Tag"] == "BLUR").sum()                 if "Audit_Tag" in res.columns else n_c
        mi_pct = round((mi_c / total) * 100, 1) if total else 0

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Processed", f"{total:,}")
        k2.metric("✅ Not Blur", f"{nb_c:,}", f"{round((nb_c/total)*100,1)}%")
        k3.metric("⚠️ Blur", f"{bl_c:,}", f"{round((bl_c/total)*100,1)}%", delta_color="inverse")
        k4.metric("🔄 Manual Review", f"{mi_c:,}", f"{mi_pct}%", delta_color="inverse")
        k5.metric("🤖 Auto-resolved", f"{round(100-mi_pct,1)}%", "of batch")

        if mi_pct > 10:
            st.warning(f"⚠️ Manual Intervention is {mi_pct}% — above 10% target. Adjust blur threshold or widen confidence bands.")
        else:
            st.success(f"✅ Manual Intervention is {mi_pct}% — within the <10% target!")

        st.markdown("---")
        ch1, ch2 = st.columns(2)
        with ch1:
            if "Audit_Tag" in res.columns:
                tag_counts = res["Audit_Tag"].value_counts()
                st.pyplot(plot_blur_tag_bar(tag_counts))
                plt.close('all')
        with ch2:
            score_col = "System_Blur_Score" if "System_Blur_Score" in res.columns else "Blur_Score"
            if score_col in res.columns:
                st.pyplot(plot_blur_histogram(res[score_col], blur_threshold))
                plt.close('all')

        # Tier breakdown for blur mode
        if "Tier_Used" in res.columns:
            st.pyplot(plot_tier_breakdown(res["Tier_Used"]))
            plt.close('all')

        # Audit table
        st.markdown("### 🔍 Audit Explorer")
        filter_opt = st.radio("Filter:", ["All","Not Blur ✅","Blur ⚠️","Manual Review 🔄"], horizontal=True)
        if "Not Blur" in filter_opt: view = res[res["Audit_Tag"] == "NOT BLUR"]
        elif "Blur ⚠️" in filter_opt: view = res[res["Audit_Tag"] == "BLUR"]
        elif "Manual" in filter_opt: view = res[res["Audit_Tag"] == "MANUAL INTERVENTION"]
        else: view = res

        score_col = "System_Blur_Score" if "System_Blur_Score" in res.columns else "Blur_Score"
        dcols = [c for c in [url_col, score_col, "Audit_Tag", "Tier_Used", "Reasoning"] if c and c in view.columns]
        st.dataframe(view[dcols], use_container_width=True, height=400)

    # ── FULL MODERATION RESULTS (MENU / LTBM / VIDEO) ────────────
    else:
        mi_pct = round((m_c / total) * 100, 1) if total else 0

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Processed", f"{total:,}")
        k2.metric("✅ GO", f"{g_c:,}", f"{round((g_c/total)*100,1)}%")
        k3.metric("❌ NO GO", f"{n_c:,}", f"{round((n_c/total)*100,1)}%", delta_color="inverse")
        k4.metric("⚠️ Manual", f"{m_c:,}", f"{mi_pct}%", delta_color="inverse")
        k5.metric("🤖 Automated", f"{round(100-mi_pct,1)}%", "of total batch")

        if mi_pct > 10:
            st.warning(f"⚠️ Manual Intervention is {mi_pct}% — above 10% target. Add a Gemini key or lower the similarity threshold.")
        else:
            st.success(f"✅ Manual Intervention is {mi_pct}% — within the <10% target!")

        st.markdown("---")

        # Row 1: donut + tier breakdown
        ch1, ch2 = st.columns(2)
        with ch1:
            st.pyplot(plot_decision_donut(g_c, n_c, m_c))
            plt.close('all')
        with ch2:
            if "Tier_Used" in res.columns:
                st.pyplot(plot_tier_breakdown(res["Tier_Used"]))
                plt.close('all')

        # Row 2: similarity histogram
        if "Similarity_Score" in res.columns:
            st.pyplot(plot_similarity_histogram(res["Similarity_Score"], sim_threshold))
            plt.close('all')

        # Row 3: blur histogram + blur vs similarity scatter
        ch3, ch4 = st.columns(2)
        with ch3:
            if "Blur_Score" in res.columns:
                st.pyplot(plot_blur_histogram(res["Blur_Score"], blur_threshold))
                plt.close('all')
        with ch4:
            if all(c in res.columns for c in ["Blur_Score","Similarity_Score","Final_Tag"]):
                st.pyplot(plot_blur_vs_score_scatter(res["Blur_Score"], res["Similarity_Score"], res["Final_Tag"]))
                plt.close('all')

        # Row 4: top companies chart (if name col exists)
        if name_col and name_col in res.columns:
            st.pyplot(plot_top_companies(res[name_col], res.get("Final_Tag","")))
            plt.close('all')

        # Audit Explorer
        st.markdown("---")
        st.markdown("### 🔍 Audit Explorer")
        filter_opt = st.radio("Filter:", ["All","GO ✅","NO GO ❌","Manual Intervention ⚠️"], horizontal=True)
        if "GO ✅" in filter_opt: view = res[res["Final_Tag"] == "GO"]
        elif "NO GO" in filter_opt: view = res[res["Final_Tag"] == "NO GO"]
        elif "Manual" in filter_opt: view = res[res["Final_Tag"] == "MANUAL INTERVENTION"]
        else: view = res

        display_cols = [c for c in [url_col, name_col, "Blur_Score", "Similarity_Score",
                                     "OCR_Text", "Final_Tag", "Tier_Used", "Reasoning",
                                     "Duration_Sec"] if c and c in view.columns]
        st.dataframe(view[display_cols], use_container_width=True, height=400)

    # ── DOWNLOAD ─────────────────────────────────────────────────
    out_buf = io.BytesIO()
    with pd.ExcelWriter(out_buf, engine='openpyxl') as writer:
        res.to_excel(writer, index=False, sheet_name="Moderation Report")
    out_buf.seek(0)
    st.download_button(
        label="📥 Download Full Report (Excel)",
        data=out_buf.getvalue(),
        file_name="JD_MagicBox_v2_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
