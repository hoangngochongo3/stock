"""Vietnamese explanations shown when hovering column headers in the Streamlit tables.

Column names stay as the pipeline produces them (same as the CSV files and CLI
output); only the hover text is added.
"""
from typing import Dict

import pandas as pd

COLUMN_HELP: Dict[str, str] = {
    # ----- Prediction -----
    "Rank": "Thứ hạng theo ML_Score, từ cao xuống thấp.",
    "Ticker": "Mã cổ phiếu. Đuôi .VN = sàn Việt Nam trên Yahoo Finance.",
    "Data_Through": (
        "Ngày của phiên giao dịch mới nhất có trong dữ liệu. "
        "Dự đoán là cho phiên KẾ TIẾP sau ngày này."
    ),
    "ML_Score": (
        "Xác suất (0–1) mô hình cho rằng phiên kế tiếp là ngày tăng/giảm mạnh "
        "(giá đóng cửa chênh giá mở cửa quá ngưỡng đã chọn khi train). "
        "Ví dụ 0.10 = 10%."
    ),
    "ML_Signal": "Xếp loại từ ML_Score: HIGH nếu > 0.6, NEUTRAL nếu 0.4–0.6, LOW nếu < 0.4.",
    "Risk": (
        "Mức rủi ro theo biên độ dao động trung bình 20 phiên: Low (< 2%/phiên), "
        "Medium (2–3.5%), High (3.5–5%), Very High (> 5%)."
    ),
    "Vol_Ratio": (
        "Biên độ dao động hôm nay so với trung bình 20 phiên. "
        "1.0 = bình thường, > 1.5 = dao động mạnh bất thường, < 0.7 = rất êm."
    ),
    "Vol_Pctl": (
        "Mức dao động hiện tại đứng ở bách phân vị nào so với các phiên gần đây (0–100). "
        "Ví dụ 90 = dao động mạnh hơn 90% số phiên."
    ),
    "Suggestion": (
        "Phong cách đầu tư gợi ý theo mức rủi ro: Conservative (nắm giữ dài hạn), "
        "Moderate (lướt sóng vài ngày–tuần), Aggressive (giao dịch chủ động), "
        "Speculative (chỉ đánh trong ngày)."
    ),
    "Recommendation": (
        "Gợi ý tự động theo quy tắc: Consider BUYING/SELLING (tín hiệu HIGH và rủi ro thấp–vừa), "
        "Trade with caution (HIGH nhưng rủi ro cao), Wait (tín hiệu LOW), Monitor (chưa rõ)."
    ),
    "Combined": "Toàn bộ nhận định ghép lại: tín hiệu ML, mức rủi ro, điều kiện biến động và gợi ý.",
    # ----- Top features (Train) -----
    "Factor": (
        "Tên đặc trưng mô hình dùng. Tiền tố Lag_ = giá trị của phiên trước "
        "(ví dụ Lag_RSI = RSI của phiên liền trước)."
    ),
    "Weight": "Mức độ quan trọng của đặc trưng trong mô hình (tổng mọi đặc trưng = 1).",
    # ----- Factor ranking -----
    "rank": "Thứ hạng theo điểm (diem), từ cao xuống thấp.",
    "ngay": "Ngày chạy xếp hạng.",
    "ma": "Mã cổ phiếu (đã bỏ đuôi .VN).",
    "thi_truong": "Thị trường. VN = Việt Nam.",
    "tin_hieu": (
        "Tín hiệu kỹ thuật: HIGH (đạt từ 5 tiêu chí trở lên), WATCH (3–4 tiêu chí, nên theo dõi), "
        "NO_TRADE (dưới 3 tiêu chí)."
    ),
    "diem": "Số tiêu chí đạt chia cho tổng số tiêu chí (7, hoặc 8 khi có dữ liệu VN30). 1.0 = đạt hết.",
    "gia": "Giá đóng cửa phiên mới nhất (đồng).",
    "thay_doi_%": "Phần trăm thay đổi giá đóng cửa so với phiên trước.",
    "kl_x_tb": "Khối lượng phiên mới nhất gấp bao nhiêu lần trung bình 20 phiên. 1.5 = cao hơn 50%.",
    "rsi": "Chỉ số RSI 14 phiên (0–100). Trên 70 thường coi là 'quá mua', dưới 30 là 'quá bán'.",
    "muc_tieu": "Mức giá cao nhất ước tính trong 5 phiên tới, dựa trên biên độ dao động lịch sử.",
    "yeu_to": (
        "Các tiêu chí mã này đạt được, ví dụ above_ma20 (giá trên MA20), rsi_bullish, gap_up, "
        "bb_squeeze, tích_lũy, beats_VN30. Xem giải thích chi tiết ở trang Giới thiệu."
    ),
    # ----- Volatility -----
    "Year": "Năm.",
    "Month": "Tháng.",
    "Avg_Range_Pct": (
        "Biên độ dao động trung bình mỗi phiên trong kỳ, tính bằng (Cao nhất − Thấp nhất) / "
        "Giá đóng cửa × 100. Ví dụ 2.0 = trung bình mỗi phiên giá dao động khoảng 2%."
    ),
    # ----- Volume -----
    "Date": "Ngày giao dịch.",
    "Open": "Giá mở cửa.",
    "High": "Giá cao nhất trong phiên.",
    "Low": "Giá thấp nhất trong phiên.",
    "Close": "Giá đóng cửa.",
    "Volume": "Khối lượng cổ phiếu khớp lệnh trong phiên.",
    "Volume_Today": "Khối lượng của phiên mới nhất.",
    "Price_Change_Pct": "Phần trăm thay đổi giá đóng cửa so với phiên trước.",
    "Price_Change_Pct_Today": "Phần trăm thay đổi giá của phiên mới nhất so với phiên trước.",
    "Vol_MA_10": "Khối lượng trung bình 10 phiên gần nhất.",
    "Vol_MA_20": "Khối lượng trung bình 20 phiên gần nhất.",
    "Vol_MA_60": "Khối lượng trung bình 60 phiên gần nhất.",
    "Vol_Ratio_10": "Khối lượng phiên này chia cho trung bình 10 phiên.",
    "Vol_Ratio_20": "Khối lượng phiên này chia cho trung bình 20 phiên. 1.0 = bình thường.",
    "Is_Volume_Spike": "True nếu khối lượng ≥ 1.5 lần trung bình 20 phiên (đột biến).",
    "Is_Low_Volume": "True nếu khối lượng ≤ 0.7 lần trung bình 20 phiên (giao dịch thưa).",
    "Volume_Spike": "Yes nếu phiên mới nhất có khối lượng đột biến (≥ 1.5 lần trung bình 20 phiên).",
    "Low_Volume": "Yes nếu phiên mới nhất giao dịch thưa (≤ 0.7 lần trung bình 20 phiên).",
    "Vol_Effort": "Khối lượng mang dấu theo chiều giá: dương khi giá tăng, âm khi giá giảm, 0 khi đứng giá.",
    "Effort_Sum_10": "Tổng Vol_Effort 10 phiên gần nhất. Dương = tiền vào nhiều hơn, âm = tiền ra nhiều hơn.",
    "Volume_Trend": (
        "Accumulation (tích lũy: khối lượng ngày tăng giá áp đảo trong 10 phiên), "
        "Distribution (phân phối: khối lượng ngày giảm giá áp đảo), Neutral (cân bằng)."
    ),
    "Volume_Trend_MA": (
        "So khối lượng trung bình 10 phiên với 20 phiên: Increasing (cao hơn > 5%), "
        "Decreasing (thấp hơn > 5%), Stable (gần bằng)."
    ),
}


def column_config_for(df: pd.DataFrame) -> Dict[str, object]:
    """Streamlit column_config giving each known column its hover explanation."""
    import streamlit as st

    return {
        col: st.column_config.Column(help=COLUMN_HELP[col])
        for col in df.columns
        if col in COLUMN_HELP
    }
