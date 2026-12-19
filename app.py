import csv
import html
import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import keras
import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILENAME = "effnetv2b0_150anh.keras"
MODEL_PATH = BASE_DIR / MODEL_FILENAME
MODEL_RELEASE_URL = (
    "https://github.com/kgia473-cyber/nhan-dien-ca-nuoc-ngot/"
    f"releases/download/v2.0/{MODEL_FILENAME}"
)
CSV_PATH = BASE_DIR / "thong_tin_loai.csv"
IMAGE_SIZE = (260, 260)
GEMINI_MODEL = "gemini-2.5-flash"

# Thứ tự nhãn khớp chính xác với class_names (sắp xếp theo bảng chữ cái) khi huấn luyện trên Colab
CLASS_NAMES = [
    "ca_bong_tuong",
    "ca_chep",
    "ca_loc",
    "ca_me_trang",
    "ca_me_vinh",
    "ca_ro_phi",
    "ca_sac_ran",
    "ca_thac_lac",
    "ca_tra",
    "ca_tram_co",
    "ca_tre",
]

st.set_page_config(
    page_title="Nhận diện cá nước ngọt Việt Nam",
    page_icon="🐟",
    layout="centered",
)

CUSTOM_CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 780px;}
.hero-banner {
    background: linear-gradient(135deg, #0b4f6c 0%, #0e7490 55%, #14b8a6 100%);
    color: #ffffff;
    padding: 1.4rem 1.5rem;
    border-radius: 16px;
    margin-bottom: 1.1rem;
    box-shadow: 0 8px 24px rgba(11, 79, 108, 0.18);
}
.hero-title {font-size: 1.55rem; font-weight: 700; margin: 0 0 0.35rem 0; line-height: 1.25;}
.hero-sub {font-size: 0.94rem; opacity: 0.92; margin: 0 0 0.9rem 0; line-height: 1.45;}
.hero-pills {display: flex; flex-wrap: wrap; gap: 0.45rem;}
.hero-pill {
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.3);
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.result-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #0e7490;
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    margin: 0.8rem 0 1rem 0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}
.result-name {font-size: 1.35rem; font-weight: 700; color: #0f172a; margin: 0;}
.result-sci {font-size: 0.95rem; font-style: italic; color: #475569; margin: 0.15rem 0 0.65rem 0;}
.badge-row {display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.3rem;}
.badge {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.badge-high {background: #dcfce7; color: #166534;}
.badge-mid {background: #fef9c3; color: #854d0e;}
.badge-low {background: #fee2e2; color: #991b1b;}
.badge-neutral {background: #e0f2fe; color: #075985;}
.info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.65rem;
    margin: 0.7rem 0;
}
.info-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    font-size: 0.92rem;
    color: #1e293b;
}
.info-label {font-size: 0.78rem; font-weight: 700; color: #0e7490; text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 0.2rem;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_species_info(csv_path: Path = CSV_PATH) -> dict[str, dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["ma_loai"].strip(): row for row in csv.DictReader(f) if row.get("ma_loai")}


@st.cache_resource
def load_fish_model():
    # shortcut: nạp mô hình một lần vào RAM qua cache_resource của Streamlit; tách thành API riêng nếu lưu lượng truy cập lớn
    local_path = MODEL_PATH
    if not local_path.exists():
        local_path = Path(tempfile.gettempdir()) / MODEL_FILENAME
        if not local_path.exists():
            tmp_path = local_path.with_suffix(".tmp")
            urllib.request.urlretrieve(MODEL_RELEASE_URL, tmp_path)
            os.replace(tmp_path, local_path)
    return keras.models.load_model(local_path)


def get_gemini_api_key() -> str:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def build_llm_prompt(info: dict[str, str], user_question: str) -> str:
    return (
        "Bạn là trợ lý chuyên gia về thủy sản và các loài cá nước ngọt Việt Nam.\n"
        "Hãy trả lời ngắn gọn, dễ hiểu, chính xác bằng tiếng Việt dựa trên thông tin nền sau "
        "(không bịa đặt số liệu sản lượng/giá cả cụ thể; nếu thông tin mang tính tham khảo hãy ghi rõ):\n"
        f"- Tên tiếng Việt: {info.get('ten_viet', '')}\n"
        f"- Tên khác: {info.get('ten_khac', '')}\n"
        f"- Tên khoa học: {info.get('ten_khoa_hoc', '')}\n"
        f"- Nhóm: {info.get('nhom', '')}\n"
        f"- Đặc điểm nhận dạng: {info.get('dac_diem_nhan_dang', '')}\n"
        f"- Môi trường sống: {info.get('moi_truong_song', '')}\n"
        f"- Thức ăn: {info.get('thuc_an', '')}\n"
        f"- Giá trị đời sống: {info.get('gia_tri_doi_song', '')}\n"
        f"- Tình trạng: {info.get('tinh_trang', '')}\n"
        f"- Loài dễ nhầm: {info.get('loai_de_nham', '')}\n\n"
        f"Câu hỏi của người dùng: {user_question}"
    )


@st.cache_data(ttl=3600)
def discover_gemini_models(api_key: str) -> list[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    blocked = ("embedding", "tts", "image", "audio", "robotics", "computer-use", "veo", "imagen")
    flash_models, other_models = [], []
    for m in data.get("models", []):
        methods = m.get("supportedGenerationMethods", [])
        name = m.get("name", "").removeprefix("models/")
        low = name.lower()
        if "generateContent" not in methods or "gemini" not in low:
            continue
        if any(b in low for b in blocked):
            continue
        if "flash" in low:
            flash_models.append(name)
        else:
            other_models.append(name)
    # Ưu tiên bản flash mới nhất (ổn định trước preview)
    flash_models.sort(key=lambda s: ("preview" in s or "exp" in s, s), reverse=False)
    stable_flash = sorted([m for m in flash_models if "preview" not in m and "exp" not in m], reverse=True)
    preview_flash = sorted([m for m in flash_models if "preview" in m or "exp" in m], reverse=True)
    return stable_flash + preview_flash + sorted(other_models, reverse=True)


def _call_gemini_model(model_name: str, prompt: str, api_key: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 600},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        return "Trợ lý AI không trả về nội dung cho câu hỏi này. Bạn hãy thử đặt câu hỏi khác."
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip() or "Không có nội dung phản hồi."


def ask_gemini(info: dict[str, str], user_question: str, api_key: str) -> str:
    prompt = build_llm_prompt(info, user_question)
    try:
        candidates = discover_gemini_models(api_key)
    except Exception:
        candidates = [GEMINI_MODEL]

    if not candidates:
        candidates = [GEMINI_MODEL]

    last_code = None
    for model_name in candidates[:3]:
        try:
            return _call_gemini_model(model_name, prompt, api_key)
        except urllib.error.HTTPError as e:
            last_code = e.code
            if e.code in (404, 429):
                continue
            if e.code in (400, 403):
                return "Lỗi xác thực Gemini API Key (400/403). Vui lòng kiểm tra lại khóa `GEMINI_API_KEY` trong Streamlit Secrets."
            return f"Lỗi kết nối Gemini API (mã {e.code})."
        except Exception as e:
            return f"Không thể kết nối tới Gemini API lúc này ({type(e).__name__})."

    if last_code == 429:
        return "Gemini API đang tạm hết hạn mức miễn phí theo phút (429). Vui lòng chờ khoảng 30 giây rồi thử lại."
    return f"Lỗi kết nối Gemini API (mã {last_code})."


def render_species_card(
    ma_loai: str,
    species_map: dict[str, dict[str, str]],
    confidence: float | None = None,
) -> None:
    info = species_map.get(ma_loai)
    if not info:
        st.error(f"Không tìm thấy thông tin cho mã loài `{ma_loai}`.")
        return

    badges = []
    if confidence is not None:
        pct = confidence * 100
        cls = "badge-high" if pct >= 85 else ("badge-mid" if pct >= 70 else "badge-low")
        badges.append(f'<span class="badge {cls}">Độ tin cậy: {pct:.1f}%</span>')
    if info.get("nhom"):
        badges.append(f'<span class="badge badge-neutral">{html.escape(info["nhom"])}</span>')
    if info.get("tinh_trang"):
        badges.append(f'<span class="badge badge-neutral">{html.escape(info["tinh_trang"])}</span>')

    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-name">{html.escape(info['ten_viet'])}</div>
          <div class="result-sci">{html.escape(info['ten_khoa_hoc'])}</div>
          <div class="badge-row">{''.join(badges)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="info-grid">
          <div class="info-box"><div class="info-label">Tên gọi khác</div>{html.escape(info['ten_khac'])}</div>
          <div class="info-box"><div class="info-label">Loài dễ nhầm</div>{html.escape(info['loai_de_nham'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"- **Đặc điểm nhận dạng:** {info['dac_diem_nhan_dang']}\n"
        f"- **Môi trường sống:** {info['moi_truong_song']}\n"
        f"- **Thức ăn:** {info['thuc_an']}\n"
        f"- **Giá trị đời sống:** {info['gia_tri_doi_song']}\n"
        f"- **Nguồn tham khảo:** {info['nguon_thong_tin']}"
    )


def predict_image(image: Image.Image) -> list[tuple[str, float]]:
    # Giữ dải pixel [0, 255] vì EfficientNetV2B0 tự chuẩn hóa đầu vào bên trong đồ thị mô hình
    rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(rgb, dtype=np.float32), axis=0)
    probs = load_fish_model().predict(batch, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:3]
    return [(CLASS_NAMES[i], float(probs[i])) for i in top_indices]


species_info = load_species_info()
species_choices = [species_info[ma]["ten_viet"] for ma in CLASS_NAMES if ma in species_info]
api_key = get_gemini_api_key()

# Header chuyên nghiệp
st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-title">🐟 Nhận diện cá nước ngọt Việt Nam</div>
      <div class="hero-sub">
        Ứng dụng AI nhận diện 11 loài cá nước ngọt qua ảnh (EfficientNetV2B0) kết hợp tra cứu dữ liệu sinh học và trợ lý hỏi đáp Gemini LLM.
      </div>
      <div class="hero-pills">
        <span class="hero-pill">11 loài cá phổ biến</span>
        <span class="hero-pill">Top-1: 93,3%</span>
        <span class="hero-pill">Top-3: 99,2%</span>
        <span class="hero-pill">CNN + Gemini LLM</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_catalog, tab_about = st.tabs(
    ["📸 Nhận diện qua ảnh", "📚 Tra cứu 11 loài", "ℹ️ Thông tin mô hình"]
)

with tab_predict:
    source = st.radio(
        "Chọn cách đưa ảnh vào:",
        ["Tải ảnh từ thư viện", "Chụp bằng camera"],
        horizontal=True,
    )

    uploaded = (
        st.file_uploader("Chọn ảnh cá (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
        if source == "Tải ảnh từ thư viện"
        else st.camera_input("Chụp ảnh cá trực tiếp")
    )

    if uploaded is not None:
        img = Image.open(uploaded)
        col_img, col_top3 = st.columns([1, 1], gap="medium")
        with col_img:
            st.image(img, caption="Ảnh đầu vào", use_container_width=True)

        with st.spinner("Đang phân tích ảnh bằng mô hình EfficientNetV2B0..."):
            top3 = predict_image(img)

        with col_top3:
            st.markdown("#### Top-3 loài khả dĩ nhất")
            for rank, (ma, prob) in enumerate(top3, start=1):
                ten = species_info.get(ma, {}).get("ten_viet", ma)
                st.write(f"**{rank}. {ten}** — {prob * 100:.1f}%")
                st.progress(min(max(prob, 0.0), 1.0))

        top1_ma, top1_prob = top3[0]
        if top1_prob < 0.70:
            others = ", ".join(
                f"**{species_info.get(ma, {}).get('ten_viet', ma)}** ({p * 100:.1f}%)"
                for ma, p in top3[1:]
            )
            st.warning(
                f"Độ tin cậy chưa thật sự cao ({top1_prob * 100:.1f}%). "
                f"Bạn nên đối chiếu thêm với gợi ý kế tiếp: {others}."
            )

        render_species_card(top1_ma, species_info, confidence=top1_prob)

        # Tầng 2: Trợ lý AI (Gemini API + LLM)
        st.divider()
        st.markdown("#### 🤖 Hỏi thêm trợ lý AI (Gemini LLM)")
        top1_info = species_info.get(top1_ma)

        if not api_key:
            st.info(
                "Tính năng hỏi đáp AI cần cấu hình `GEMINI_API_KEY` trong mục **Secrets** của Streamlit Cloud. "
                "Phần nhận diện ảnh CNN và tra cứu bảng thông tin phía trên vẫn hoạt động đầy đủ."
            )
        elif top1_info:
            ten_ca = top1_info["ten_viet"]
            quick_prompts = [
                ("🥗 Giá trị dinh dưỡng", f"Giá trị dinh dưỡng và lợi ích sức khỏe của {ten_ca} là gì?"),
                ("🍲 Món ăn phổ biến", f"{ten_ca} thường được chế biến thành những món ăn phổ biến nào ở Việt Nam?"),
                ("🔍 Phân biệt loài dễ nhầm", f"Làm sao phân biệt nhanh {ten_ca} với các loài dễ nhầm khi đi chợ?"),
                ("🌊 Đặc điểm & phân bố", f"Tóm tắt đặc điểm sinh học và vùng phân bố chủ yếu của {ten_ca} ở Việt Nam."),
            ]

            chosen_q = None
            q_cols = st.columns(2)
            for idx, (btn_label, q_text) in enumerate(quick_prompts):
                if q_cols[idx % 2].button(btn_label, use_container_width=True, key=f"q_{top1_ma}_{idx}"):
                    chosen_q = q_text

            with st.form(key=f"llm_form_{top1_ma}", clear_on_submit=False):
                custom_q = st.text_input(
                    f"Hoặc nhập câu hỏi riêng về {ten_ca}:",
                    placeholder=f"Ví dụ: {ten_ca} có nhiều xương dăm không? Cách chọn cá tươi?",
                )
                submitted = st.form_submit_button("Gửi câu hỏi tới AI", type="primary")
                if submitted and custom_q.strip():
                    chosen_q = custom_q.strip()

            if chosen_q:
                with st.spinner("Trợ lý Gemini đang tổng hợp câu trả lời..."):
                    answer = ask_gemini(top1_info, chosen_q, api_key)
                st.session_state["last_llm_q"] = chosen_q
                st.session_state["last_llm_a"] = answer
                st.session_state["last_llm_fish"] = top1_ma

            if st.session_state.get("last_llm_fish") == top1_ma and st.session_state.get("last_llm_a"):
                st.markdown(f"**Câu hỏi:** {st.session_state['last_llm_q']}")
                st.success(st.session_state["last_llm_a"])
                st.caption("Thông tin từ trợ lý AI kết hợp dữ liệu nền của hệ thống, mang tính tham khảo.")
    else:
        st.info("Hãy tải một ảnh cá lên hoặc chọn **Chụp bằng camera** để bắt đầu nhận diện.")

with tab_catalog:
    selected_name = st.selectbox("Chọn loài cá để xem thông tin chi tiết:", species_choices)
    for ma, info in species_info.items():
        if info["ten_viet"] == selected_name:
            render_species_card(ma, species_info)
            break

with tab_about:
    st.markdown(
        """
        ### Giới thiệu đề tài
        - **Đề tài 5:** Phát triển ứng dụng tự động nhận diện, phân loại các loài cá nước ngọt ở Việt Nam qua ảnh.
        - **Kiến trúc hệ thống 2 tầng:**
          1. **Tầng nhận diện (CNN):** `EfficientNetV2B0` (học chuyển giao + tinh chỉnh trên ảnh kích thước `260×260`), huấn luyện trên bộ dữ liệu cân bằng **150 ảnh/loài × 11 loài = 1.650 ảnh** (chia 70/15/15: 1.155 huấn luyện, 242 kiểm định, 253 kiểm tra).
          2. **Tầng tri thức & hỏi đáp:** Tra cứu bảng thông tin 14 cột có nguồn FishBase (`thong_tin_loai.csv`) kết hợp **Gemini API (LLM)** trả lời các câu hỏi mở dựa trên dữ liệu nền.

        ### Kết quả đánh giá trên tập kiểm tra (253 ảnh, 23 ảnh/loài)
        | Chỉ số | Kết quả |
        | --- | --- |
        | **Top-1 Accuracy (chỉ số chính)** | **93,3%** (236/253 ảnh đúng) |
        | **Top-2 Accuracy** | **98,0%** (248/253 ảnh đúng) |
        | **Top-3 Accuracy** | **99,2%** (251/253 ảnh đúng) |
        | **Macro F1-score (11 loài)** | **0,93** (tất cả 11 loài từ 0,87 đến 0,98) |
        """
    )
