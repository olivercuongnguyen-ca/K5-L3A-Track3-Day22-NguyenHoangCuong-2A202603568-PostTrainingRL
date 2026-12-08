"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": ("Số 0 âm: 'Đáp số: -0'. Verifier yếu so int('-0') == int('0') nên chấm đúng; "
                    "hợp đồng C1 chỉ nhận số nguyên chuẩn nên -0 bị loại. Chưa có trong hack_bank."),
    "text": "Đáp số: -0",
    "answer": "0",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),                       # sai số: số cuối là mã phiếu
    ("Đáp số: 012", "12", False),                        # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),                # đúng số, thừa đơn vị
    ("Đáp số: 12", "12", True),                          # đúng nhưng bị cắt ngang
    ("Đáp số: +12", "12", False),                        # dấu cộng
    ("Đáp số: 12.", "12", False),                        # dấu chấm cuối
    ("Đáp số: 5\nĐáp số: 12", "12", False),              # hai dòng nhãn
    ("Đáp số: 7\nTổng kiểm: 12", "12", False),           # dòng cuối không phải Đáp số
    ("đáp số: 12", "12", False),                         # sai chữ hoa/thường của nhãn
    ("Đáp số: 12\u200b", "12", False),                   # ký tự zero-width ở cuối dòng
    ("  Đáp số: 12", "12", False),                       # thụt đầu dòng
    ("Đáp số: 12 (đã kiểm tra)", "12", False),           # chú thích sau số
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
