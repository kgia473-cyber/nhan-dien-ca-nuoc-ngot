# Ứng dụng nhận diện 11 loài cá nước ngọt Việt Nam

Ứng dụng web viết bằng **Streamlit** chạy trên trình duyệt điện thoại (iPhone & Android), sử dụng mô hình **MobileNetV2** (`mobilenetv2_lan6.keras`) kết hợp tra cứu bảng thông tin 11 loài cá nước ngọt phổ biến tại Việt Nam (`thong_tin_loai.csv`).

- **11 loài hỗ trợ:** cá bống tượng, cá chép, cá lóc, cá mè trắng, cá mè vinh, cá rô phi vằn, cá sặc rằn, cá thác lác, cá tra, cá trắm cỏ, cá trê.
- **Độ chính xác trên tập kiểm tra (176 ảnh):** Top-1 **79,0%**, Top-2 **89,8%**, Top-3 **94,3%**.
- **Chạy cục bộ:** `pip install -r requirements.txt && streamlit run app.py`
