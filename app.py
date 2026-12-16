import csv
from pathlib import Path

import keras
import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mobilenetv2_lan6.keras"
CSV_PATH = BASE_DIR / "thong_tin_loai.csv"
IMAGE_SIZE = (224, 224)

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


@st.cache_data
def load_species_info(csv_path: Path = CSV_PATH) -> dict[str, dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["ma_loai"].strip(): row for row in csv.DictReader(f) if row.get("ma_loai")}


@st.cache_resource
def load_fish_model():
    # shortcut: nạp mô hình một lần vào RAM qua cache_resource của Streamlit; tách thành API riêng nếu lưu lượng truy cập lớn
    return keras.models.load_model(MODEL_PATH)


def format_species_markdown(
    ma_loai: str,
    species_map: dict[str, dict[str, str]],
    confidence: float | None = None,
) -> str:
    info = species_map.get(ma_loai)
    if not info:
        return f"Không tìm thấy thông tin cho mã loài `{ma_loai}`."

    header = f"### {info['ten_viet']} (*{info['ten_khoa_hoc']}*)"
    if confidence is not None:
        header += f" — Độ tin cậy: **{confidence * 100:.1f}%**"

    lines = [
        header,
        f"- **Tên gọi khác:** {info['ten_khac']}",
        f"- **Nhóm:** {info['nhom']}",
        f"- **Tình trạng:** {info['tinh_trang']}",
        f"- **Đặc điểm nhận dạng:** {info['dac_diem_nhan_dang']}",
        f"- **Môi trường sống:** {info['moi_truong_song']}",
        f"- **Thức ăn:** {info['thuc_an']}",
        f"- **Giá trị đời sống:** {info['gia_tri_doi_song']}",
        f"- **Loài dễ nhầm:** {info['loai_de_nham']}",
        f"- **Nguồn tham khảo:** {info['nguon_thong_tin']}",
    ]
    return "\n".join(lines)


def predict_image(image: Image.Image) -> list[tuple[str, float]]:
    # Giữ dải pixel [0, 255] vì mobilenet_v2.preprocess_input đã nằm sẵn trong đồ thị mô hình
    rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(rgb, dtype=np.float32), axis=0)
    probs = load_fish_model().predict(batch, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:3]
    return [(CLASS_NAMES[i], float(probs[i])) for i in top_indices]


species_info = load_species_info()
species_choices = [species_info[ma]["ten_viet"] for ma in CLASS_NAMES if ma in species_info]

st.title("🐟 Nhận diện 11 loài cá nước ngọt Việt Nam")
st.caption(
    "Chụp ảnh trực tiếp trên điện thoại hoặc tải ảnh từ thư viện để nhận diện loài cá "
    "(mô hình MobileNetV2, hiển thị Top-3 loài khả dĩ nhất và tra cứu thông tin chi tiết)."
)

tab_predict, tab_catalog = st.tabs(["Nhận diện qua ảnh", "Tra cứu 11 loài cá"])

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
        st.image(img, caption="Ảnh đầu vào", use_container_width=True)

        with st.spinner("Đang nhận diện loài cá..."):
            top3 = predict_image(img)

        st.subheader("Top-3 loài khả dĩ nhất")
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

        st.divider()
        st.markdown(format_species_markdown(top1_ma, species_info, confidence=top1_prob))
    else:
        st.info("Hãy tải một ảnh cá lên hoặc chọn **Chụp bằng camera** để bắt đầu nhận diện.")

with tab_catalog:
    selected_name = st.selectbox("Chọn loài cá để xem thông tin:", species_choices)
    for ma, info in species_info.items():
        if info["ten_viet"] == selected_name:
            st.markdown(format_species_markdown(ma, species_info))
            break
