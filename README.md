# Ứng dụng nhận diện 11 loài cá nước ngọt Việt Nam

Ứng dụng web viết bằng **Streamlit** chạy trên trình duyệt điện thoại (iPhone & Android), kết hợp mô hình **EfficientNetV2B0** (`effnetv2b0_150anh.keras`) với bảng thông tin sinh học (`thong_tin_loai.csv`) và trợ lý hỏi đáp **Gemini API (LLM)**.

- **11 loài hỗ trợ (cân bằng 150 ảnh/loài):** cá bống tượng, cá chép, cá lóc, cá mè trắng, cá mè vinh, cá rô phi vằn, cá sặc rằn, cá thác lác, cá tra, cá trắm cỏ, cá trê.
- **Độ chính xác trên tập kiểm tra (253 ảnh):** Top-1 **93,3%**, Top-2 **98,0%**, Top-3 **99,2%**.
- **Cấu hình API (tùy chọn cho Tầng 2 LLM):** thêm `GEMINI_API_KEY = "..."` vào mục **Secrets** của Streamlit Community Cloud.
- **Chạy cục bộ:** `pip install -r requirements.txt && streamlit run app.py`
