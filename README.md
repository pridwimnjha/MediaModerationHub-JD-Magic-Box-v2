# 🎬 MediaModerationHub — JD Magic Box v2

> An automated image & video moderation pipeline for local business listings, built with **EasyOCR + OpenCV + Google Gemini** in a 2-tier (+ manual fallback) architecture.

**🔗 Live App:** [huggingface.co/spaces/PridwimnJha1/MediaModerationHub](https://huggingface.co/spaces/PridwimnJha1/MediaModerationHub)

---

## 📌 Overview

Local business directories (like Justdial) receive thousands of user-uploaded images and videos daily — menus, storefronts, product photos, promotional videos. Manually reviewing every upload doesn't scale.

**MediaModerationHub** automates this review using a tiered decision pipeline:

```
Tier 1 (Fast, Free)        Tier 2 (AI, Paid)           Tier 3 (Human)
────────────────────       ─────────────────           ───────────────
OCR + Rule-based checks  →  Gemini Vision (if needed) →  Manual Review (rare)
```

Target: **<10% of items require manual intervention.**

---

## 🚀 Features

### 4 Processing Modes

| Mode | Required Columns | Use Case |
|------|------------------|----------|
| 🔍 **Blur Audit** | `image_url` | Quick blur-only quality check |
| 🍽️ **Menu Image** | `menuUrl`, `companyname` | Menu photo moderation |
| 🏢 **LTBM Full Moderation** | `product_url`, `companyName` | Full business listing image audit |
| 🎬 **Video Moderation** | `video_url`, `companyName` | Video upload moderation |

### Tier-1 Rule-Based Checks (Fast Path)

Each image/video is screened against these automated checks before ever reaching the AI:

- ✅ **Blur detection** — Laplacian variance scoring
- ✅ **Duplicate image detection** — perceptual hashing across the batch
- ✅ **Angular tilt detection** — Hough line transform on edges
- ✅ **Dark image detection** — mean brightness thresholding
- ✅ **Blank image detection** — standard deviation analysis
- ✅ **Festival / greeting banner detection** — 60+ keyword bank (Diwali, Eid, Independence Day, Navratri, etc.) to reject promotional greetings that pass OCR but aren't useful business photos
- ✅ **Smart OCR brand matching** — multi-pass sliding window + word n-gram comparison (handles brand names spanning multiple OCR boxes)

### Tier-2 AI Vision (Gemini)

Anything that doesn't resolve confidently in Tier-1 escalates to **Google Gemini 2.5 Flash** with a structured prompt covering 17 image and 9 video rejection categories — including objectionable content, copyright/watermarks, irrelevant content, and quality issues.

### Tier-3 Manual Fallback

Genuinely ambiguous cases (Gemini confidence too low, or no Gemini key configured) are flagged for human review — kept intentionally rare.

### Reporting

- Live in-app dashboard: GO/NO-GO/Manual donut chart, tier usage breakdown, similarity histograms
- Downloadable Excel report with per-row decision, reasoning, and scores

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| UI | [Streamlit](https://streamlit.io) |
| OCR | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| Image/Video processing | [OpenCV](https://opencv.org) |
| AI Vision (Tier-2) | [Google Gemini](https://aistudio.google.com) |
| Data handling | Pandas, OpenPyXL |
| Hosting | [Hugging Face Spaces](https://huggingface.co/spaces) (Docker SDK) |

---

## ⚙️ Setup & Deployment

### Run Locally

```bash
git clone https://huggingface.co/spaces/PridwimnJha1/MediaModerationHub
cd MediaModerationHub
pip install -r requirements.txt

export GEMINI_API_KEY="your-key-here"   # never hardcode this
streamlit run app.py
```

### Deploy on Hugging Face Spaces

1. Create a new Space → SDK: **Docker** → Template: **Streamlit**
2. Upload `app.py`, `requirements.txt`, `Dockerfile`, `README.md`
3. Go to **Settings → Variables and Secrets → New Secret**
   - Name: `GEMINI_API_KEY`
   - Value: your key from [aistudio.google.com](https://aistudio.google.com)
4. Space builds and deploys automatically

> 🔑 **Security note:** The Gemini API key is never hardcoded or exposed in the UI for public deployments — it's read from the environment via `os.environ.get("GEMINI_API_KEY")`, set as a Hugging Face Secret.

---

## 📂 Input Format

Upload a `.csv` or `.xlsx` file with columns matching your selected mode.

**Example — LTBM Full Moderation:**

```csv
product_url,companyName
https://example.com/img1.jpg,Sharma Electronics
https://example.com/img2.jpg,Gupta Cafe
```

Column names are auto-normalized — common variants like `companyName`, `company_name`, `Company Name`, and `CompanyName` are all accepted.

---

## 📊 Output Columns

| Column | Description |
|---|---|
| `Blur_Score` | Laplacian variance (higher = sharper) |
| `OCR_Text` | Raw text extracted from the image/video |
| `Similarity_Score` | Brand-name match confidence (0–1) |
| `Final_Tag` | `GO` / `NO GO` / `MANUAL INTERVENTION` |
| `Tier_Used` | Which tier made the final decision |
| `Reasoning` | Human-readable explanation for the decision |

---

## ⚠️ Known Limitations

- **Copyright detection** is not automated — clean stock photos without watermarks or text can occasionally pass Tier-1 and Tier-2. This is a known limitation shared by most automated moderation systems and is caught by the manual review team.
- Free-tier Hugging Face Spaces run on CPU — OCR throughput is slower than a GPU-backed deployment for very large batches.

---

## 📄 License

This project is for internal business-listing moderation use. Update this section with your organization's licensing terms as applicable.
