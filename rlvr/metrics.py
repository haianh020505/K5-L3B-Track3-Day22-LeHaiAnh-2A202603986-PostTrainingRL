"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    keys_a = set(a.keys())
    if not keys_a or keys_a != set(b.keys()) or keys_a != set(families.keys()):
        raise ValueError("a, b, and families must share the same non-empty ID set")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_delta = 0.0
    for task_id in keys_a:
        if not _is_nonempty_str(task_id):
            raise ValueError("IDs must be non-empty str")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_number(va) and _is_number(vb)):
            raise ValueError("a and b values must be finite numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("family names must be non-empty str")
        delta = float(va) - float(vb)
        total_delta += delta
        by_family[fam].append((task_id, delta))

    strata: list[list[float]] = []
    for fam in sorted(by_family):
        entries = sorted(by_family[fam], key=lambda item: item[0])
        strata.append([delta for _, delta in entries])

    total_ids = len(keys_a)
    mean_delta = float(total_delta / total_ids)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for vals in strata:
            m = len(vals)
            for _ in range(m):
                acc += vals[rng.randrange(m)]
        boot_means.append(acc / total_ids)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return mean_delta, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(group_rows: list[dict], tasks: dict[str, tuple[list[dict], dict]],
                     k_list: tuple[int, ...]) -> dict:
    result: dict[str, float] = {}
    num_tasks = len(tasks)
    for k in k_list:
        total_pk = 0.0
        for sampled, _ in tasks.values():
            c = sum(r["correct"] for r in sampled)
            total_pk += pass_at_k(len(sampled), c, k)
        result[f"pass_at_{k}"] = float(total_pk / num_tasks)

    result["greedy_accuracy"] = float(sum(g["correct"] for _, g in tasks.values()) / num_tasks)
    n_rows = len(group_rows)
    result["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / n_rows)
    result["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / n_rows)
    result["mean_length"] = float(sum(r["length"] for r in group_rows) / n_rows)
    return result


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
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list must be a sequence of unique positive ints")
    ks: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints")
        seen_k.add(k)
        ks.append(k)
    ks_tuple = tuple(ks)

    if not rows:
        return {}

    by_ckpt_rows: dict[str, list[dict]] = defaultdict(list)
    by_ckpt_fam_rows: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pair_family: dict[tuple[str, str], str] = {}
    pair_indices: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_sampled: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_greedy: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        s_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family, and id must be non-empty str")
        if not _is_int(s_idx) or s_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, tid)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"conflicting family for ({ckpt}, {tid})")
        pair_family[pair] = fam

        if s_idx in pair_indices[pair]:
            raise ValueError(f"duplicate sample_idx {s_idx} for ({ckpt}, {tid})")
        pair_indices[pair].add(s_idx)

        if greedy:
            pair_greedy[pair].append(row)
        else:
            pair_sampled[pair].append(row)

        by_ckpt_rows[ckpt].append(row)
        by_ckpt_fam_rows[ckpt][fam].append(row)

    max_k = max(ks_tuple) if ks_tuple else 0
    ckpt_tasks: dict[str, dict[str, tuple[list[dict], dict]]] = defaultdict(dict)
    ckpt_fam_tasks: dict[str, dict[str, dict[str, tuple[list[dict], dict]]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for pair, fam in pair_family.items():
        ckpt, tid = pair
        sampled = pair_sampled[pair]
        greedy_list = pair_greedy[pair]
        if len(greedy_list) != 1:
            raise ValueError(f"expected exactly 1 greedy row for ({ckpt}, {tid}), got {len(greedy_list)}")
        if len(sampled) < 1 or len(sampled) < max_k:
            raise ValueError(f"insufficient sampled rows for ({ckpt}, {tid}): {len(sampled)} < {max(1, max_k)}")
        entry = (sampled, greedy_list[0])
        ckpt_tasks[ckpt][tid] = entry
        ckpt_fam_tasks[ckpt][fam][tid] = entry

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt_rows):
        entry = _aggregate_group(by_ckpt_rows[ckpt], ckpt_tasks[ckpt], ks_tuple)
        entry["by_family"] = {
            fam: _aggregate_group(by_ckpt_fam_rows[ckpt][fam], ckpt_fam_tasks[ckpt][fam], ks_tuple)
            for fam in sorted(by_ckpt_fam_rows[ckpt])
        }
        summary[ckpt] = entry

    return summary
