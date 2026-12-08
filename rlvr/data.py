"""Split tasks and calibrate offline group sampling."""

import json
import math
import re

from rlvr.prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_TOKEN = re.compile(r"\s*(?:(-?[0-9]+)|([-+*()]))")


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _tokenize(expr):
    """Tách thành token. Dấu âm chỉ là một phần literal khi đứng ở vị trí toán hạng."""
    tokens, pos, expect_operand = [], 0, True
    while True:
        while pos < len(expr) and expr[pos] in " \t\n\r":
            pos += 1
        if pos >= len(expr):
            return tokens
        ch = expr[pos]
        if expect_operand and ch == "-" and pos + 1 < len(expr) and expr[pos + 1] in "0123456789":
            end = pos + 1
            while end < len(expr) and expr[end] in "0123456789":
                end += 1
            tokens.append(("num", int(expr[pos:end])))
            pos, expect_operand = end, False
        elif ch in "0123456789":
            end = pos
            while end < len(expr) and expr[end] in "0123456789":
                end += 1
            tokens.append(("num", int(expr[pos:end])))
            pos, expect_operand = end, False
        elif ch in "+-*":
            tokens.append(("op", ch))
            pos, expect_operand = pos + 1, True
        elif ch == "(":
            tokens.append(("(", ch))
            pos, expect_operand = pos + 1, True
        elif ch == ")":
            tokens.append((")", ch))
            pos, expect_operand = pos + 1, False
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")


def _join(op, left, right):
    if op in "+*" and right < left:
        left, right = right, left
    return "(" + left + op + right + ")"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else (None, None)

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while peek() in (("op", "+"), ("op", "-")):
            op = tokens[pos][1]
            pos += 1
            node = _join(op, node, parse_term())
        return node

    def parse_term():
        nonlocal pos
        node = parse_atom()
        while peek() == ("op", "*"):
            pos += 1
            node = _join("*", node, parse_atom())
        return node

    def parse_atom():
        nonlocal pos
        kind, value = peek()
        if kind == "num":
            pos += 1
            return str(int(value))
        if kind == "(":
            pos += 1
            node = parse_expr()
            if peek()[0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc")
            pos += 1
            return node
        raise ValueError("Biểu thức sai cú pháp")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Biểu thức sai cú pháp")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("rows phải là list và heldout_families là tập tên họ")
    heldout = set(heldout_families)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng")
        if not isinstance(row.get("expr"), str):
            raise ValueError("Trường expr phải là str")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Trường prompt phải là danh sách message")
        if row.get("split") not in _SPLITS:
            raise ValueError("Trường split phải là train_pool, dev hoặc heldout")
        if row["family"] not in heldout and row["split"] == "heldout":
            raise ValueError("Họ không thuộc heldout_families không được có split heldout")

    def order(row):
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        return (row["id"], _SPLIT_PRIORITY[row["split"]], canonical)

    out = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for row in sorted(rows, key=order):
        digest = prompt_hash(row["prompt"])
        fingerprint = expr_fingerprint(row["expr"])
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        split = "heldout" if row["family"] in heldout else row["split"]
        out[split].append(dict(row))
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if not _is_num(p) or not 0 <= p <= 1 or not _is_int(G) or G < 1:
        raise ValueError("p phải thuộc [0, 1] và G là int >= 1")
    if G == 1 or p == 0 or p == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _check_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    seen = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(row.get("family"), str) or not row["family"]:
            raise ValueError("family phải là str khác rỗng")
        if not _is_int(row.get("c")) or not 0 <= row["c"] <= 8:
            raise ValueError("c phải là int từ 0 đến 8")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n, nếu có, phải bằng 8")
        if row["id"] in seen:
            raise ValueError(f"ID trùng: {row['id']}")
        seen.add(row["id"])


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    _check_passrates(passrates)
    if (not _is_int(n) or n < 0 or not _is_int(lo) or not _is_int(hi)
            or not 0 <= lo <= hi <= 8 or not isinstance(per_family, bool)):
        raise ValueError("Tham số ngoài miền")
    eligible = sorted((r for r in passrates if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài thỏa điều kiện")
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    queues = {}
    for r in eligible:
        queues.setdefault(r["family"], []).append(r["id"])
    names = sorted(queues)
    cursor = {name: 0 for name in names}
    chosen = []
    while len(chosen) < n:
        for name in names:
            if len(chosen) >= n:
                break
            if cursor[name] < len(queues[name]):
                chosen.append(queues[name][cursor[name]])
                cursor[name] += 1
    return chosen


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    _check_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp")
    by_id = {r["id"]: r["c"] for r in passrates}
    values = []
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID: {task_id}")
        values.append(zero_std_prob(by_id[task_id] / 8, G))
    return sum(values) / len(values) if values else 0.0
