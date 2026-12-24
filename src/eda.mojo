from std.math import sqrt
from data import load_match_data
from metrics import fmt_fixed, fmt_pct


def summarize(vals: List[Float64]) -> Tuple[Float64, Float64, Float64, Float64]:
    var n = len(vals)
    var s = 0.0
    var mn = vals[0]
    var mx = vals[0]
    for i in range(n):
        var v = vals[i]
        s += v
        if v < mn:
            mn = v
        if v > mx:
            mx = v
    var mean = s / Float64(n)
    var var_s = 0.0
    for i in range(n):
        var d = vals[i] - mean
        var_s += d * d
    return (mean, sqrt(var_s / Float64(n)), mn, mx)


def run_eda(season: String) raises:
    var feats = List[String]()
    feats.append("diff_ts2_mu_sum")
    feats.append("diff_jnet_z_sum")
    feats.append("diff_skills_total_z_sum")
    feats.append("diff_skills_progress_rate_sum")
    feats.append("diff_org_avg_ts2_mu_sum")
    feats.append("diff_inevent_ccwm_sum")

    var data = load_match_data(season, feats, drop_ties=False)
    var n = data.n_rows

    var n_qual = 0
    var n_elim = 0
    var n_tie = 0
    var ro_tot = List[Int](length=7, fill=0)
    var ro_red = List[Int](length=7, fill=0)
    var ro_blue = List[Int](length=7, fill=0)
    var ro_tie = List[Int](length=7, fill=0)
    var cold_form = 0
    var cold_ie = 0

    for i in range(n):
        var ro = data.round_order[i]
        if ro >= 1 and ro <= 6:
            ro_tot[ro] += 1
            if data.y[i] == 1.0:
                ro_red[ro] += 1
            elif data.y[i] == 0.0:
                ro_blue[ro] += 1
            else:
                ro_tie[ro] += 1
        if data.is_elim[i] == 0:
            n_qual += 1
        else:
            n_elim += 1
        if data.y[i] < 0.0:
            n_tie += 1
        if data.red_form_mp[i] == 0.0 or data.blue_form_mp[i] == 0.0:
            cold_form += 1
        if data.red_ie_mp[i] == 0.0 or data.blue_ie_mp[i] == 0.0:
            cold_ie += 1

    print("\n" + season + ": " + String(n) + " matches (" + String(n_qual) + " quals, " + String(n_elim) + " elims, " + String(n_tie) + " ties)")
    print("  cold start: form=" + fmt_pct(Float64(cold_form) / Float64(n)) + ", in_event=" + fmt_pct(Float64(cold_ie) / Float64(n)))

    print("Red win rate by round (1=Qual, 2=R16, 3=QF, 4=SF, 5=Final, 6=RR):")
    for ro in range(1, 7):
        if ro_tot[ro] == 0:
            continue
        var nt = ro_red[ro] + ro_blue[ro]
        print(
            "  r=" + String(ro)
            + " n=" + String(ro_tot[ro])
            + " red=" + fmt_pct(Float64(ro_red[ro]) / Float64(max(1, nt)))
            + " ties=" + String(ro_tie[ro])
        )

    var rs = summarize(data.red_score)
    var bs = summarize(data.blue_score)
    var mg = summarize(data.margin)
    print("Scores:")
    print("  red:    mean=" + fmt_fixed(rs[0], 2) + " std=" + fmt_fixed(rs[1], 2) + " [" + fmt_fixed(rs[2], 0) + ", " + fmt_fixed(rs[3], 0) + "]")
    print("  blue:   mean=" + fmt_fixed(bs[0], 2) + " std=" + fmt_fixed(bs[1], 2) + " [" + fmt_fixed(bs[2], 0) + ", " + fmt_fixed(bs[3], 0) + "]")
    print("  margin: mean=" + fmt_fixed(mg[0], 2) + " std=" + fmt_fixed(mg[1], 2))

    print("Univariate sign accuracy (non-tie, non-zero):")
    for j in range(len(feats)):
        var q_ok = 0
        var q_n = 0
        var e_ok = 0
        var e_n = 0
        for i in range(n):
            var v = data.X[i, j]
            if data.y[i] < 0.0 or v == 0.0:
                continue
            var ok = (v > 0.0 and data.y[i] == 1.0) or (v < 0.0 and data.y[i] == 0.0)
            if data.is_elim[i] == 0:
                q_n += 1
                if ok:
                    q_ok += 1
            else:
                e_n += 1
                if ok:
                    e_ok += 1
        print(
            "  " + feats[j]
            + ": qual=" + fmt_pct(Float64(q_ok) / Float64(max(1, q_n)))
            + " elim=" + fmt_pct(Float64(e_ok) / Float64(max(1, e_n)))
        )


def main() raises:
    run_eda("pushback")
    run_eda("override")
