from molars import DataFrame
from strata import HistGradientBoostingClassifier, LogisticRegression, Matrix, StandardScaler

from data import MatchData, load_match_data
from metrics import eval_subset, fmt_metrics, fmt_pct, logit, sigmoid


def build_features() -> Tuple[List[String], List[Int]]:
    var names = List[String]()
    var modes = List[Int]()

    def add(n: String, m: Int) {mut names, mut modes}:
        names.append(n)
        modes.append(m)

    add("ts2_red_win_prob", 2)
    add("ts2_mov_red_win_prob", 2)
    add("diff_ts2_mu_sum", 1)
    add("diff_ts2_cons_sum", 1)
    add("diff_ts2_mov_mu_sum", 1)
    add("diff_ts2_mu_max", 1)
    add("diff_ts2_mu_min", 1)
    add("total_ts2_sigma_rms", 0)
    add("diff_opr_z_sum", 1)
    add("diff_dpr_z_sum", 1)
    add("diff_ccwm_z_sum", 1)
    add("diff_opr_z_max", 1)
    add("diff_opr_z_min", 1)
    add("diff_ccwm_z_max", 1)
    add("diff_ccwm_z_min", 1)
    add("diff_joff_z_sum", 1)
    add("diff_jdef_z_sum", 1)
    add("diff_jnet_z_sum", 1)
    add("diff_jnet_z_max", 1)
    add("diff_jnet_z_min", 1)
    add("diff_delta_mu_30d_sum", 1)
    add("diff_delta_mu_last_event_sum", 1)
    add("diff_delta_opr_z_30d_sum", 1)
    add("diff_delta_ccwm_z_ema_sum", 1)
    add("diff_form_win_rate_sum", 1)
    add("diff_form_win_rate_last10_sum", 1)
    add("diff_form_margin_z_mean_sum", 1)
    add("diff_form_margin_z_std_sum", 1)
    add("diff_form_low_score_rate_sum", 1)
    add("diff_form_matches_played_sum", 1)
    add("diff_sos_avg_opp_mu_sum", 1)
    add("diff_sos_max_event_tier_sum", 1)
    add("diff_org_avg_ts2_mu_sum", 1)
    add("diff_org_team_count_sum", 1)
    add("diff_pair_matches_together", 1)
    add("diff_skills_driver_z_sum", 1)
    add("diff_skills_prog_z_sum", 1)
    add("diff_skills_total_z_sum", 1)
    add("diff_skills_total_z_max", 1)
    add("diff_skills_total_z_min", 1)
    add("diff_skills_prog_z_max", 1)
    add("diff_skills_prog_z_min", 1)
    add("diff_skills_total_norm_sum", 1)
    add("diff_skills_has_skills_sum", 1)
    add("diff_skills_has_prog_sum", 1)
    add("diff_skills_prog_ratio_sum", 1)
    add("diff_skills_events_count_sum", 1)
    add("diff_skills_delta_z_last_event_sum", 1)
    add("diff_skills_delta_z_30d_sum", 1)
    add("diff_skills_progress_rate_sum", 1)
    add("diff_skills_progress_rate_max", 1)
    add("diff_skills_progress_rate_min", 1)
    add("diff_skills_prev_season_total_z_sum", 1)
    add("diff_ts2_prev_season_mu_sum", 1)
    add("is_elim", 0)
    add("round_order", 0)
    add("event_tier", 0)
    add("season_day", 0)
    add("diff_inevent_win_rate_sum", 1)
    add("diff_inevent_margin_mean_sum", 1)
    add("diff_inevent_ccwm_sum", 1)
    add("diff_inevent_ccwm_max", 1)
    add("diff_inevent_ccwm_min", 1)
    add("diff_inevent_matches_played_sum", 1)
    add("diff_inevent_ema_margin_sum", 1)
    add("diff_inevent_ema_margin_max", 1)
    add("diff_inevent_ema_margin_min", 1)
    add("diff_inevent_last3_wr_sum", 1)
    add("diff_inevent_last3_low_rate_sum", 1)
    return (names^, modes^)


def swap_val(v: Float64, mode: Int) -> Float64:
    return -v if mode == 1 else ((1.0 - v) if mode == 2 else v)


def blend(a: List[Float64], b: List[Float64], wa: Float64) -> List[Float64]:
    var out = List[Float64](capacity=len(a))
    for i in range(len(a)):
        out.append(sigmoid(wa * logit(a[i]) + (1.0 - wa) * logit(b[i])))
    return out^


def blend3(a: List[Float64], b: List[Float64], c: List[Float64], wa: Float64, wb: Float64, wc: Float64) -> List[Float64]:
    var out = List[Float64](capacity=len(a))
    for i in range(len(a)):
        out.append(sigmoid(wa * logit(a[i]) + wb * logit(b[i]) + wc * logit(c[i])))
    return out^


def print_row(tag: String, y: List[Float64], p: List[Float64], elim: List[Int]):
    var ma = eval_subset("ALL", y, p, elim, -1)
    var mq = eval_subset("QUAL", y, p, elim, 0)
    var me = eval_subset("ELIM", y, p, elim, 1)
    print("  " + tag + " | " + fmt_metrics("ALL", ma) + " | qual=" + fmt_pct(mq[0]) + " | elim=" + fmt_pct(me[0]))


def fit_strata(
    data: MatchData,
    modes: List[Int],
    n_cols: Int,
    train_frac: Float64,
) raises -> Tuple[List[Float64], List[Float64], List[Float64], List[Int]]:
    var split = Int(Float64(data.n_rows) * train_frac)
    var n_val = data.n_rows - split

    var X_tr = Matrix[DType.float64](2 * split, n_cols, 0.0)
    var y_tr = List[Scalar[DType.float64]](capacity=2 * split)
    for i in range(split):
        y_tr.append(data.y[i])
        for j in range(n_cols):
            X_tr[i, j] = data.X[i, j]
    for i in range(split):
        y_tr.append(1.0 - data.y[i])
        for j in range(n_cols):
            X_tr[split + i, j] = swap_val(data.X[i, j], modes[j])

    var X_va = Matrix[DType.float64](n_val, n_cols, 0.0)
    var X_vs = Matrix[DType.float64](n_val, n_cols, 0.0)
    var y_va = List[Float64](capacity=n_val)
    var elim_va = List[Int](capacity=n_val)
    for i in range(n_val):
        var src = split + i
        y_va.append(data.y[src])
        elim_va.append(data.is_elim[src])
        for j in range(n_cols):
            var v = data.X[src, j]
            X_va[i, j] = v
            X_vs[i, j] = swap_val(v, modes[j])

    var hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.04)
    hgb.fit(X_tr, y_tr)
    var hgb_o = hgb.predict_proba(X_va)
    var hgb_s = hgb.predict_proba(X_vs)

    var scaler = StandardScaler()
    scaler.fit(X_tr)
    var lr = LogisticRegression()
    lr.fit(scaler.transform(X_tr), y_tr)
    var lr_o = lr.predict_proba(scaler.transform(X_va))
    var lr_s = lr.predict_proba(scaler.transform(X_vs))

    var p_hgb = List[Float64](capacity=n_val)
    var p_lr = List[Float64](capacity=n_val)
    for i in range(n_val):
        p_hgb.append(0.5 * (hgb_o[i, 1] + (1.0 - hgb_s[i, 1])))
        p_lr.append(0.5 * (lr_o[i, 1] + (1.0 - lr_s[i, 1])))
    return (p_hgb^, p_lr^, y_va^, elim_va^)


def run_split(
    season: String,
    tag: String,
    data: MatchData,
    modes: List[Int],
    n_cols: Int,
    train_frac: Float64,
    mut summary_csv: String,
) raises:
    var name = season + "_" + tag
    print("\n" + name)
    var res = fit_strata(data, modes, n_cols, train_frac)
    var p_hgb = res[0].copy()
    var p_lr = res[1].copy()
    var y_va = res[2].copy()
    var elim_va = res[3].copy()

    var hgb_csv = String("y_true,is_elim,p_hgb,p_lr\n")
    for i in range(len(y_va)):
        hgb_csv += String(Int(y_va[i])) + "," + String(elim_va[i]) + "," + String(p_hgb[i]) + "," + String(p_lr[i]) + "\n"
    with open("models/hgb_val_preds_" + name + ".csv", "w") as f:
        f.write(hgb_csv)

    var nn_df = DataFrame.read_csv("models/nn_ens_val_preds_" + name + ".csv")
    var p_nn_col = nn_df["p_nn"]
    var p_nn = List[Float64](capacity=nn_df.num_rows())
    for i in range(nn_df.num_rows()):
        p_nn.append(p_nn_col.get_float64(i))

    print_row("LR       ", y_va, p_lr, elim_va)
    print_row("HGB      ", y_va, p_hgb, elim_va)
    print_row("NN 3-seed", y_va, p_nn, elim_va)

    var m_hgb = eval_subset("ALL", y_va, p_hgb, elim_va, -1)
    var m_nn = eval_subset("ALL", y_va, p_nn, elim_va, -1)
    var best = m_nn

    var ws = List[Float64]()
    ws.append(0.50)
    ws.append(0.70)
    ws.append(0.80)
    for wi in range(len(ws)):
        var pb = blend(p_nn, p_hgb, ws[wi])
        print_row("NN/HGB " + String(Int(ws[wi] * 100.0)), y_va, pb, elim_va)
        var mb = eval_subset("ALL", y_va, pb, elim_va, -1)
        if mb[1] < best[1]:
            best = mb

    var p3 = blend3(p_nn, p_hgb, p_lr, 0.65, 0.25, 0.10)
    print_row("3-way    ", y_va, p3, elim_va)
    var m3 = eval_subset("ALL", y_va, p3, elim_va, -1)
    if m3[1] < best[1]:
        best = m3

    summary_csv += (
        name + ",HGB," + String(m_hgb[0]) + "," + String(m_hgb[1]) + "," + String(m_hgb[2]) + "," + String(m_hgb[3]) + "\n"
        + name + ",NN," + String(m_nn[0]) + "," + String(m_nn[1]) + "," + String(m_nn[2]) + "," + String(m_nn[3]) + "\n"
        + name + ",Ensemble," + String(best[0]) + "," + String(best[1]) + "," + String(best[2]) + "," + String(best[3]) + "\n"
    )


def main() raises:
    var cat = build_features()
    var names = cat[0].copy()
    var modes = cat[1].copy()

    var pb = load_match_data("pushback", names, drop_ties=True)
    var ov = load_match_data("override", names, drop_ties=True)

    var summary_csv = String("benchmark,model,acc,ll,brier,auc\n")
    run_split("pushback", "preevent", pb, modes, 58, 0.80, summary_csv)
    run_split("pushback", "live", pb, modes, 69, 0.80, summary_csv)
    run_split("override", "preevent", ov, modes, 58, 0.75, summary_csv)
    run_split("override", "live", ov, modes, 69, 0.75, summary_csv)

    with open("models/improvement_summary.csv", "w") as f:
        f.write(summary_csv)
