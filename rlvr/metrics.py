"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_str(x):
    return isinstance(x, str) and bool(x)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("n, c, k ngoài miền")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID và không rỗng")
    for key in a:
        if not _is_str(key) or not _is_str(families[key]):
            raise ValueError("ID và họ phải là str khác rỗng")
        for value in (a[key], b[key]):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Giá trị phải là số hữu hạn")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters phải dương và seed phải là int")
    by_family = {}
    for key in sorted(a):
        by_family.setdefault(families[key], []).append(a[key] - b[key])
    groups = [by_family[name] for name in sorted(by_family)]
    total = sum(len(g) for g in groups)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for deltas in groups:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        means.append(acc / total)
    means.sort()

    def pick(p):
        index = math.ceil(round(p * iters, 9)) - 1
        return means[min(max(index, 0), iters - 1)]

    point = sum(d for g in groups for d in g) / total
    return point, pick(0.025), pick(0.975)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple)) or not all(_is_int(k) and k > 0 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải là dãy int dương duy nhất")
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("checkpoint", "family", "id"):
            if not _is_str(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là 0 hoặc 1")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm")
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    families = {}
    for (checkpoint, task_id), group in pairs.items():
        if len({r["family"] for r in group}) != 1:
            raise ValueError(f"ID {task_id} thuộc nhiều họ")
        if len({r["sample_idx"] for r in group}) != len(group):
            raise ValueError(f"Trùng sample_idx ở {task_id}")
        regular = sum(1 for r in group if not r["greedy"])
        if regular < 1 or len(group) - regular != 1:
            raise ValueError(f"{task_id} cần ít nhất một mẫu thường và đúng một greedy")
        if any(k > regular for k in k_list):
            raise ValueError("k lớn hơn số mẫu thường")

    def mean(values):
        return sum(values) / len(values)

    def stats(group_ids, by_id):
        flat = [r for task_id in group_ids for r in by_id[task_id]]
        out = {}
        for k in k_list:
            out[f"pass_at_{k}"] = mean([
                pass_at_k(sum(1 for r in by_id[t] if not r["greedy"]),
                          sum(r["correct"] for r in by_id[t] if not r["greedy"]), k)
                for t in group_ids])
        out["greedy_accuracy"] = mean([r["correct"] for r in flat if r["greedy"]])
        out["format_rate"] = mean([float(r["formatted"]) for r in flat])
        out["truncation_rate"] = mean([float(r["truncated"]) for r in flat])
        out["mean_length"] = mean([r["length"] for r in flat])
        return out

    result = {}
    for checkpoint in sorted({c for c, _ in pairs}):
        by_id = {t: g for (c, t), g in pairs.items() if c == checkpoint}
        fam_of = {t: g[0]["family"] for t, g in by_id.items()}
        entry = stats(sorted(by_id), by_id)
        entry["by_family"] = {
            fam: stats(sorted(t for t in by_id if fam_of[t] == fam), by_id)
            for fam in sorted(set(fam_of.values()))}
        result[checkpoint] = entry
    return result
