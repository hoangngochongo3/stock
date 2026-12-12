"""'Giới thiệu' page: plain-language explanation of the app for newcomers."""
from typing import Callable

import streamlit as st

GoTo = Callable[[str], None]


def _open_button(label: str, page: str, go_to: GoTo, key: str) -> None:
    st.button(f"Mở trang {label} →", key=key, on_click=go_to, args=(page,))


def render_intro_page(pages: dict, go_to: GoTo) -> None:
    """
    Args:
        pages: mapping of short ids to sidebar page labels
               (train, predict, factor, volatility, volume, howto)
        go_to: callback that switches the sidebar to the given page label
    """
    st.header("Giới thiệu")

    # 1. What the app does --------------------------------------------------
    st.subheader("1. App này làm gì?")
    st.markdown(
        """
App giúp bạn **xem nhanh tình trạng kỹ thuật của các cổ phiếu Việt Nam** (ACB, TCB, HPG…)
và **thử dự đoán phiên giao dịch kế tiếp có phải là ngày tăng (hoặc giảm) mạnh không**.

- Dữ liệu là giá và khối lượng giao dịch hằng ngày, lấy miễn phí từ Yahoo Finance.
- Một phần dùng **quy tắc kỹ thuật** quen thuộc (giá so với đường trung bình, RSI, khối lượng…).
- Một phần dùng **máy học (machine learning)**: máy tự tìm quy luật trong dữ liệu quá khứ
  để ước lượng xác suất cho phiên sắp tới.
        """
    )

    # 2. Where to start -----------------------------------------------------
    st.subheader("2. Mới vào thì bắt đầu từ đâu?")
    st.markdown("Gợi ý đi theo thứ tự này, từ dễ đến khó:")
    steps = [
        ("factor", "Xếp hạng kỹ thuật",
         "Không cần chuẩn bị gì. Chọn vài mã, bấm chạy để xem mã nào đang có nhiều tín hiệu kỹ thuật tốt."),
        ("volatility", "Biến động giá",
         "Xem mỗi mã thường dao động bao nhiêu % một phiên, để biết mã nào 'hiền', mã nào 'sóng gió'."),
        ("volume", "Khối lượng",
         "Xem dòng tiền gần đây: khối lượng đang tăng hay giảm, có phiên đột biến không."),
        ("train", "Huấn luyện mô hình",
         "Cho máy học từ dữ liệu quá khứ (1–3 phút), rồi đọc bảng tổng kết xem mô hình tốt đến đâu."),
        ("predict", "Dự đoán",
         "Dùng mô hình vừa huấn luyện để xem xác suất cho phiên kế tiếp."),
    ]
    for i, (pid, label, desc) in enumerate(steps, start=1):
        col_text, col_btn = st.columns([4, 1.4])
        col_text.markdown(f"**Bước {i}: {label}.** {desc}")
        with col_btn:
            _open_button(label, pages[pid], go_to, key=f"start_{pid}")

    # 3. Each page ----------------------------------------------------------
    st.subheader("3. Từng trang dùng để làm gì và đọc kết quả thế nào?")
    st.caption("Mẹo: trong mọi bảng, rê chuột vào tên cột để xem giải thích của cột đó.")

    with st.expander("Xếp hạng kỹ thuật (Factor ranking)", expanded=False):
        st.markdown(
            """
**Dùng để:** chấm điểm nhanh các mã theo 7–8 tiêu chí kỹ thuật. Không dùng máy học.

**Đọc kết quả:**
- **tin_hieu**: `HIGH` = đạt từ 5 tiêu chí trở lên, `WATCH` = 3–4 tiêu chí (đáng theo dõi),
  `NO_TRADE` = dưới 3 tiêu chí.
- **diem**: tỉ lệ tiêu chí đạt được (1.0 = đạt hết).
- **yeu_to**: các tiêu chí mã đạt được:
  - `above_ma20`, `above_ma50`: giá đang nằm trên đường trung bình 20 / 50 phiên, tức xu hướng ngắn / trung hạn đang tốt.
  - `rsi_bullish`: RSI trong vùng 40–65, đà tăng khỏe nhưng chưa "quá nóng".
  - `gap_up`: giá mở cửa cao hơn giá đóng cửa hôm trước.
  - `obv_bullish`: khối lượng đang ủng hộ chiều tăng (chỉ báo OBV đi lên).
  - `bb_squeeze`: dải Bollinger đang hẹp lại, giá đi ngang tích lũy, thường là trước một đợt biến động.
  - `tích_lũy`: giá tăng kèm khối lượng cao hơn 1.2 lần bình thường.
  - `beats_VN30`: hôm nay mã tăng tốt hơn chỉ số VN30. Ngược lại hiện `vs_VN30`.
- **muc_tieu**: mức giá cao nhất ước tính trong 5 phiên tới, dựa trên biên độ dao động lịch sử.

**Ví dụ:** ACB có `tin_hieu = WATCH`, `diem = 0.5`, `yeu_to = above_ma20; rsi_bullish (55); gap_up (+0.5%); beats_VN30 (+0.8%)`
nghĩa là ACB đạt 4/8 tiêu chí: giá trên MA20, RSI 55 đang khỏe, mở cửa cao hơn hôm qua và hôm nay tăng tốt hơn VN30 0.8%.
            """
        )
        _open_button("Xếp hạng kỹ thuật", pages["factor"], go_to, key="page_factor")

    with st.expander("Biến động giá (Volatility)", expanded=False):
        st.markdown(
            """
**Dùng để:** biết mỗi mã thường dao động bao nhiêu trong một phiên.

**Đọc kết quả:** cột **Avg_Range_Pct** là biên độ trung bình mỗi phiên, tính theo tháng (bảng trên) hoặc theo năm (bảng dưới).

**Ví dụ:** `Avg_Range_Pct = 1.8` nghĩa là trung bình mỗi phiên, khoảng cách giữa giá cao nhất và thấp nhất
vào khoảng 1.8% giá cổ phiếu. Với giá 20.000đ thì mỗi phiên giá thường "chạy" trong khoảng 360đ.
Con số càng lớn, mã càng biến động mạnh (cơ hội lớn nhưng rủi ro cũng lớn).
            """
        )
        _open_button("Biến động giá", pages["volatility"], go_to, key="page_volatility")

    with st.expander("Khối lượng (Volume)", expanded=False):
        st.markdown(
            """
**Dùng để:** xem dòng tiền vào/ra mã gần đây.

**Đọc kết quả:** bảng **Tóm tắt mới nhất** có:
- **Vol_Ratio_20**: khối lượng hôm nay so với trung bình 20 phiên (1.0 = bình thường, 0.5 = chỉ bằng một nửa).
- **Volume_Spike / Low_Volume**: có đột biến (≥ 1.5 lần) hay giao dịch thưa (≤ 0.7 lần) không.
- **Volume_Trend**: `Accumulation` (tích lũy, khối lượng ngày tăng giá áp đảo trong 10 phiên) hoặc
  `Distribution` (phân phối, khối lượng ngày giảm giá áp đảo).
- **Volume_Trend_MA**: thanh khoản đang `Increasing` (tăng), `Decreasing` (giảm) hay `Stable` (ổn định).

Bảng **Chi tiết theo ngày** cho xem từng phiên.

**Ví dụ:** `Vol_Ratio_20 = 0.53`, `Low_Volume = Yes`, `Volume_Trend = Accumulation` nghĩa là hôm nay giao dịch
khá thưa, nhưng 10 phiên gần đây phe mua vẫn chiếm ưu thế.
            """
        )
        _open_button("Khối lượng", pages["volume"], go_to, key="page_volume")

    with st.expander("Huấn luyện mô hình (Train)", expanded=False):
        st.markdown(
            """
**Dùng để:** cho máy học từ dữ liệu quá khứ của các mã bạn chọn.

**Các lựa chọn:**
- **Mã cổ phiếu**: nhiều mã sẽ được gộp chung để học một mô hình chung (tối đa 20 mã).
- **Hướng dự đoán**: `increase` = tìm ngày tăng mạnh, `decrease` = tìm ngày giảm mạnh.
- **Bộ đặc trưng**: `full` = dùng đầy đủ khoảng 40 chỉ báo, `lite` = chỉ 6 chỉ báo cơ bản (nhanh hơn).
- **Ngưỡng biến động (%)**: thế nào là "mạnh". Với 2%, một phiên được tính là tăng mạnh khi giá đóng cửa
  cao hơn giá mở cửa trên 2%.

Mô hình **chỉ tồn tại trong phiên làm việc của bạn**: tải lại trang là mất và phải huấn luyện lại.
Huấn luyện xong sẽ có **bảng tổng kết** (xem mục 4 bên dưới).
            """
        )
        _open_button("Huấn luyện mô hình", pages["train"], go_to, key="page_train")

    with st.expander("Dự đoán (Prediction)", expanded=False):
        st.markdown(
            """
**Dùng để:** xem xác suất phiên kế tiếp là ngày tăng/giảm mạnh, theo mô hình vừa huấn luyện.

**Đọc kết quả:**
- **Data_Through**: ngày của phiên mới nhất có dữ liệu. Dự đoán là cho **phiên kế tiếp** sau ngày này.
- **ML_Score**: xác suất từ 0 đến 1. Ví dụ `0.10` = mô hình cho rằng có 10% khả năng.
- **ML_Signal**: `HIGH` (> 0.6), `NEUTRAL` (0.4–0.6), `LOW` (< 0.4).
- **Risk**: mức rủi ro theo biên độ dao động 20 phiên (`Low`, `Medium`, `High`, `Very High`).
- **Recommendation**: gợi ý tự động ghép từ tín hiệu ML và mức rủi ro, ví dụ
  `Consider BUYING` (cân nhắc mua), `Wait for better increase setup` (chờ thời điểm tốt hơn), `Monitor` (theo dõi).

**Ví dụ:** BID có `ML_Score = 0.10`, `ML_Signal = LOW`, `Risk = Medium` nghĩa là mô hình thấy khả năng
phiên tới BID tăng mạnh là thấp (10%), và BID có mức dao động trung bình.
            """
        )
        _open_button("Dự đoán", pages["predict"], go_to, key="page_predict")

    # 4. Reading the training summary --------------------------------------
    st.subheader("4. Đọc bảng tổng kết sau khi huấn luyện")
    st.markdown(
        """
Khi huấn luyện, app chia dữ liệu theo thời gian: **80% giai đoạn cũ để học**, **20% giai đoạn mới nhất để kiểm tra**.
Phần kiểm tra giống như một "bài thi" mà mô hình chưa được thấy đề. Sau đó mô hình được học lại trên toàn bộ dữ liệu để dự đoán.

- **Accuracy (độ chính xác)**: tỉ lệ phiên đoán đúng, tính cả ngày thường lẫn ngày mạnh.
- **Precision**: trong những lần mô hình nói "sẽ tăng mạnh", bao nhiêu % là đúng.
- **Recall**: trong tất cả những ngày thực sự tăng mạnh, mô hình bắt được bao nhiêu %.
- **F1**: điểm gộp của Precision và Recall (0 = tệ, 1 = hoàn hảo).
- **ROC-AUC**: khả năng xếp hạng. 0.5 = không hơn tung đồng xu, càng gần 1 càng tốt.
- **Ma trận nhầm lẫn**: bảng đếm số lần đoán đúng/sai cho từng loại ngày.

**Vì sao "Accuracy 93%" chưa chắc đã tốt?** Ngày tăng mạnh rất hiếm, chỉ khoảng 6–7% số phiên.
Một "mô hình" lười biếng **luôn đoán "không tăng mạnh"** cũng đúng khoảng 93%. Vì vậy hãy nhìn vào
**Precision, Recall** và mục **"So với cách đoán ngây thơ"**: mô hình chỉ thật sự có ích khi làm tốt hơn cách đoán lười đó.
        """
    )
    with st.expander("Chi tiết kỹ thuật", expanded=False):
        st.markdown(
            """
- Mô hình: Random Forest (rừng ngẫu nhiên), gồm 100 cây quyết định cùng "bỏ phiếu".
- Nhãn: phiên T được gán 1 nếu `Close > Open × (1 + ngưỡng)` (với increase) hoặc `Close < Open × (1 − ngưỡng)` (với decrease).
- Đặc trưng: chỉ báo của phiên T−1 (tiền tố `Lag_`) dùng để dự đoán phiên T. Khi dự đoán, chỉ báo của phiên mới nhất được dùng cho phiên kế tiếp.
- Chia train/test theo ngày: mọi ngày trong tập test đều sau mọi ngày trong tập train. Với nhiều mã, tất cả dùng chung một mốc ngày.
- Ma trận nhầm lẫn và Precision/Recall tính với ngưỡng xác suất 50%. Phần "Nhận xét" dùng ngưỡng HIGH (> 60%).
            """
        )

    # 5. Glossary -----------------------------------------------------------
    st.subheader("5. Từ điển thuật ngữ")
    st.markdown(
        """
| Thuật ngữ | Nghĩa đơn giản |
|---|---|
| **Mã .VN** | Mã cổ phiếu trên sàn Việt Nam theo cách ghi của Yahoo Finance, ví dụ `ACB.VN`. |
| **Phiên** | Một ngày giao dịch. Thứ 7, Chủ nhật và ngày lễ không có phiên. |
| **Giá mở cửa / đóng cửa** | Giá khớp đầu tiên / cuối cùng trong phiên. |
| **Khối lượng** | Số cổ phiếu được mua bán trong phiên. Khối lượng cao = nhiều người quan tâm. |
| **SMA / MA20 / MA50** | Đường trung bình giá 20 / 50 phiên. Giá nằm trên đường này thường cho thấy xu hướng tăng. |
| **RSI** | Thước đo "độ nóng" của giá (0–100). Trên 70 = tăng quá nhanh (quá mua), dưới 30 = giảm quá sâu (quá bán). |
| **Bollinger Bands** | Hai dải bao quanh giá. Dải hẹp lại (squeeze) = giá đang đi ngang, thường trước một đợt biến động. |
| **MACD** | Chỉ báo đà tăng/giảm, so sánh trung bình giá ngắn hạn với dài hạn. |
| **ADX** | Độ mạnh của xu hướng (không quan tâm tăng hay giảm). Trên 25 = có xu hướng rõ. |
| **OBV** | Cộng dồn khối lượng theo chiều giá. OBV đi lên = dòng tiền ủng hộ chiều tăng. |
| **ATR** | Mức dao động trung bình của giá, dùng để đo rủi ro. |
| **Biên độ dao động** | (Giá cao nhất − Giá thấp nhất) / Giá đóng cửa trong một phiên, tính bằng %. |
| **Khối lượng đột biến** | Khối lượng ≥ 1.5 lần trung bình 20 phiên. |
| **Tích lũy / Phân phối** | Khối lượng ngày tăng giá áp đảo (tích lũy) hay ngày giảm giá áp đảo (phân phối). |
| **VN30** | Chỉ số của 30 cổ phiếu lớn nhất sàn HOSE, đại diện cho thị trường chung. |
| **Gap up** | Giá mở cửa cao hơn giá đóng cửa hôm trước. |
| **Máy học / Mô hình** | Chương trình tự rút ra quy luật từ dữ liệu quá khứ thay vì được lập trình sẵn quy tắc. |
| **Huấn luyện (Train)** | Quá trình cho mô hình học từ dữ liệu. |
| **Đặc trưng (Feature)** | Các con số đầu vào cho mô hình (RSI, khối lượng…). Tiền tố `Lag_` = giá trị của phiên trước. |
| **Mô hình chung (batch)** | Một mô hình học từ nhiều mã cùng lúc. |
| **full / lite** | Bộ đặc trưng đầy đủ (khoảng 40 chỉ báo) / rút gọn (6 chỉ báo). |
| **Ngày tăng mạnh** | Phiên có giá đóng cửa cao hơn giá mở cửa quá ngưỡng đã chọn (ví dụ 2%). |
        """
    )
    with st.expander("Chi tiết kỹ thuật (tham số các chỉ báo)", expanded=False):
        st.markdown(
            """
- SMA 20 và 50 phiên trên giá đóng cửa; RSI 14 phiên (ngưỡng quá bán 30, quá mua 70); Bollinger 20 phiên, 2 độ lệch chuẩn.
- Khối lượng đột biến ≥ 1.5 × trung bình 20 phiên; khối lượng thấp ≤ 0.7 × trung bình 20 phiên.
- MACD, ADX, OBV, ATR chỉ có trong bộ `full`.
- Tham số nằm trong file `config/config.yaml`, mục `features`.
            """
        )

    # 6. FAQ -----------------------------------------------------------------
    st.subheader("6. Câu hỏi thường gặp")
    faq = [
        ("Vì sao tải lại trang thì mô hình mất?",
         "Mô hình được lưu tạm trong phiên làm việc của bạn để không ảnh hưởng tới người khác. "
         "Tải lại trang là bắt đầu phiên mới, nên cần huấn luyện lại (1–3 phút)."),
        ("Vì sao báo \"đang có người khác train\"?",
         "Để app không quá tải, mỗi lúc chỉ cho một người huấn luyện. Chờ ít phút rồi bấm lại."),
        ("Trang Dự đoán báo \"Chưa có mô hình\"?",
         "Bạn cần vào trang Huấn luyện mô hình và huấn luyện trước. Mô hình vừa huấn luyện sẽ được dùng ngay."),
        ("Dữ liệu lấy từ đâu, cập nhật khi nào?",
         "Từ Yahoo Finance, dữ liệu theo ngày từ 2023. App lưu đệm 1 giờ, nên kết quả có thể chậm tối đa 1 giờ. "
         "Nếu mở trong giờ giao dịch, phiên mới nhất có thể là phiên đang chạy dở."),
        ("Dự đoán là cho ngày nào?",
         "Cho phiên giao dịch kế tiếp sau ngày ghi ở cột Data_Through. Ví dụ dữ liệu đến thứ 6 thì dự đoán cho thứ 2 tuần sau."),
        ("Vì sao không có kết quả cho một mã?",
         "Có thể mã sai (nhớ thêm đuôi .VN), mã mới niêm yết chưa đủ dữ liệu, hoặc Yahoo tạm thời không trả dữ liệu."),
    ]
    for question, answer in faq:
        with st.expander(question):
            st.write(answer)

    # Limits -----------------------------------------------------------------
    st.subheader("Giới hạn của app")
    st.markdown(
        """
- Mô hình **chỉ học từ giá và khối lượng quá khứ**. Nó không biết tin tức, kết quả kinh doanh hay các sự kiện vĩ mô.
- Trong lần huấn luyện thử với 5 mã ngân hàng và thép (ngưỡng 2%), mô hình **không bắt được ngày tăng mạnh nào**
  trong giai đoạn kiểm tra (Recall 0%, ROC-AUC 0.54, gần như tung đồng xu). Hãy luôn xem bảng tổng kết sau khi huấn luyện.
- Các tín hiệu và gợi ý (`HIGH`, `WATCH`, `Consider BUYING`…) được **sinh tự động theo quy tắc cố định**,
  không phải ý kiến của chuyên gia.
- Thị trường có thể thay đổi: quy luật đúng trong quá khứ không chắc còn đúng trong tương lai.
        """
    )
