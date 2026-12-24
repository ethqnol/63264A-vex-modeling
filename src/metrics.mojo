from std.math import exp, log


def logit(p_raw: Float64) -> Float64:
    var p = max(1e-6, min(1.0 - 1e-6, p_raw))
    return log(p / (1.0 - p))


def sigmoid(x: Float64) -> Float64:
    if x >= 0.0:
        var z = exp(-x)
        return 1.0 / (1.0 + z)
    var z = exp(x)
    return z / (1.0 + z)


def fmt_fixed(x: Float64, digits: Int) -> String:
    var sign = "-" if x < 0.0 else ""
    var ax = -x if x < 0.0 else x
    var scale = 1
    for _ in range(digits):
        scale *= 10
    var scaled = Int(ax * Float64(scale) + 0.5)
    var whole = scaled // scale
    var frac = scaled % scale
    var frac_s = String(frac)
    while frac_s.byte_length() < digits:
        var padded = "0" + frac_s
        frac_s = padded^
    return sign + String(whole) + "." + frac_s


def fmt_pct(x: Float64) -> String:
    return fmt_fixed(x * 100.0, 2) + "%"


def fmt4(x: Float64) -> String:
    return fmt_fixed(x, 4)


def roc_auc(y_true: List[Float64], probs: List[Float64]) -> Float64:
    var n = len(y_true)
    if n == 0:
        return 0.5
    var idxs = List[Int](capacity=n)
    for i in range(n):
        idxs.append(i)

    var gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            var tmp = idxs[i]
            var tmp_p = probs[tmp]
            var j = i
            while j >= gap and probs[idxs[j - gap]] > tmp_p:
                idxs[j] = idxs[j - gap]
                j -= gap
            idxs[j] = tmp
        gap //= 2

    var n_pos = 0.0
    var n_neg = 0.0
    var rank_sum = 0.0
    var i = 0
    while i < n:
        var j = i
        var pi = probs[idxs[i]]
        while j < n and probs[idxs[j]] == pi:
            j += 1
        var avg_rank = 0.5 * Float64(i + 1 + j)
        for k in range(i, j):
            if y_true[idxs[k]] == 1.0:
                n_pos += 1.0
                rank_sum += avg_rank
            else:
                n_neg += 1.0
        i = j
    if n_pos == 0.0 or n_neg == 0.0:
        return 0.5
    return (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def eval_subset(
    label: String,
    y_all: List[Float64],
    p_all: List[Float64],
    elim_all: List[Int],
    filter_elim: Int,
) -> Tuple[Float64, Float64, Float64, Float64]:
    """Returns (acc, log_loss, brier, auc)."""
    var ys = List[Float64]()
    var ps = List[Float64]()
    var ok = 0
    var ll = 0.0
    var br = 0.0
    for i in range(len(y_all)):
        if filter_elim == -1 or elim_all[i] == filter_elim:
            var yi = y_all[i]
            var pi = max(1e-6, min(1.0 - 1e-6, p_all[i]))
            ys.append(yi)
            ps.append(pi)
            if (pi >= 0.5 and yi == 1.0) or (pi < 0.5 and yi == 0.0):
                ok += 1
            ll -= yi * log(pi) + (1.0 - yi) * log(1.0 - pi)
            var d = pi - yi
            br += d * d
    var n = len(ys)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.5)
    var inv = 1.0 / Float64(n)
    return (Float64(ok) * inv, ll * inv, br * inv, roc_auc(ys, ps))


def fmt_metrics(label: String, m: Tuple[Float64, Float64, Float64, Float64]) -> String:
    return (
        label
        + " acc=" + fmt_pct(m[0])
        + " ll=" + fmt4(m[1])
        + " brier=" + fmt4(m[2])
        + " auc=" + fmt4(m[3])
    )
