from molars import DataFrame
from strata import Matrix
from metrics import logit

comptime D_CTX = 5


struct MatchData(Movable):
    var n_rows: Int
    var n_features: Int
    var X: Matrix[DType.float64]
    var y: List[Float64]
    var is_elim: List[Int]
    var round_order: List[Int]
    var season_day: List[Int]
    var red_score: List[Float64]
    var blue_score: List[Float64]
    var margin: List[Float64]
    var red_form_mp: List[Float64]
    var blue_form_mp: List[Float64]
    var red_ie_mp: List[Float64]
    var blue_ie_mp: List[Float64]

    def __init__(
        out self,
        n_rows: Int,
        n_features: Int,
        var X: Matrix[DType.float64],
        var y: List[Float64],
        var is_elim: List[Int],
        var round_order: List[Int],
        var season_day: List[Int],
        var red_score: List[Float64],
        var blue_score: List[Float64],
        var margin: List[Float64],
        var red_form_mp: List[Float64],
        var blue_form_mp: List[Float64],
        var red_ie_mp: List[Float64],
        var blue_ie_mp: List[Float64],
    ):
        self.n_rows = n_rows
        self.n_features = n_features
        self.X = X^
        self.y = y^
        self.is_elim = is_elim^
        self.round_order = round_order^
        self.season_day = season_day^
        self.red_score = red_score^
        self.blue_score = blue_score^
        self.margin = margin^
        self.red_form_mp = red_form_mp^
        self.blue_form_mp = blue_form_mp^
        self.red_ie_mp = red_ie_mp^
        self.blue_ie_mp = blue_ie_mp^


def load_match_data(
    season: String,
    feat_names: List[String],
    drop_ties: Bool = True,
) raises -> MatchData:
    var m_df = DataFrame.read_csv("data/clean/" + season + "/matches.csv")
    var f_df = DataFrame.read_csv("data/features/" + season + "/match_features.csv")
    var total = m_df.num_rows()
    if f_df.num_rows() != total:
        raise Error("Row count mismatch for " + season)

    var col_m_mid = m_df["match_id"]
    var col_m_winner = m_df["winner"]
    var col_m_is_elim = m_df["is_elim"]
    var col_m_ro = m_df["round_order"]
    var col_m_rs = m_df["red_score"]
    var col_m_bs = m_df["blue_score"]
    var col_m_mg = m_df["margin"]

    var col_f_mid = f_df["match_id"]
    var col_f_sday = f_df["season_day"]
    var col_f_rfmp = f_df["red_form_matches_played_sum"]
    var col_f_bfmp = f_df["blue_form_matches_played_sum"]
    var col_f_riemp = f_df["red_inevent_matches_played_sum"]
    var col_f_biemp = f_df["blue_inevent_matches_played_sum"]

    var keep = List[Int](capacity=total)
    for i in range(total):
        if drop_ties and col_m_winner.get_as_string(i) == "tie":
            continue
        keep.append(i)

    var n = len(keep)
    var nf = len(feat_names)
    var X = Matrix[DType.float64](n, nf, 0.0)
    var y = List[Float64](capacity=n)
    var is_elim = List[Int](capacity=n)
    var round_order = List[Int](capacity=n)
    var season_day = List[Int](capacity=n)
    var red_score = List[Float64](capacity=n)
    var blue_score = List[Float64](capacity=n)
    var margin = List[Float64](capacity=n)
    var red_form_mp = List[Float64](capacity=n)
    var blue_form_mp = List[Float64](capacity=n)
    var red_ie_mp = List[Float64](capacity=n)
    var blue_ie_mp = List[Float64](capacity=n)

    for r in range(n):
        var i = keep[r]
        if col_m_mid.get_as_string(i) != col_f_mid.get_as_string(i):
            raise Error("match_id mismatch at row " + String(i))
        var w = col_m_winner.get_as_string(i)
        y.append(1.0 if w == "red" else (0.0 if w == "blue" else -1.0))
        is_elim.append(Int(col_m_is_elim.get_int64(i)))
        round_order.append(Int(col_m_ro.get_int64(i)))
        season_day.append(Int(col_f_sday.get_int64(i)))
        red_score.append(Float64(col_m_rs.get_int64(i)))
        blue_score.append(Float64(col_m_bs.get_int64(i)))
        margin.append(Float64(col_m_mg.get_int64(i)))
        red_form_mp.append(col_f_rfmp.get_float64(i))
        blue_form_mp.append(col_f_bfmp.get_float64(i))
        red_ie_mp.append(col_f_riemp.get_float64(i))
        blue_ie_mp.append(col_f_biemp.get_float64(i))

    for j in range(nf):
        var col = f_df[feat_names[j]]
        var is_int = False
        try:
            _ = col.get_float64(0)
        except:
            is_int = True
        if is_int:
            for r in range(n):
                X[r, j] = Float64(col.get_int64(keep[r]))
        else:
            for r in range(n):
                X[r, j] = col.get_float64(keep[r])

    return MatchData(
        n, nf, X^, y^, is_elim^, round_order^, season_day^,
        red_score^, blue_score^, margin^,
        red_form_mp^, blue_form_mp^, red_ie_mp^, blue_ie_mp^,
    )


struct TeamData(Movable):
    var n_matches: Int
    var d_team: Int
    var teams: List[Float32]
    var ctx: List[Float32]
    var ts2_logit: List[Float32]
    var margin_z: List[Float32]
    var y: List[Float32]
    var is_elim: List[Int]

    def __init__(
        out self,
        n_matches: Int,
        d_team: Int,
        var teams: List[Float32],
        var ctx: List[Float32],
        var ts2_logit: List[Float32],
        var margin_z: List[Float32],
        var y: List[Float32],
        var is_elim: List[Int],
    ):
        self.n_matches = n_matches
        self.d_team = d_team
        self.teams = teams^
        self.ctx = ctx^
        self.ts2_logit = ts2_logit^
        self.margin_z = margin_z^
        self.y = y^
        self.is_elim = is_elim^


def team_feature_names(use_live: Bool) -> List[String]:
    var names = List[String]()
    names.append("ts2_mu")
    names.append("ts2_sigma")
    names.append("ts2_cons")
    names.append("ts2_has_prev_season")
    names.append("ts2_prev_season_mu")
    names.append("ts2_mov_mu")
    names.append("ts2_mov_sigma")
    names.append("opr_z")
    names.append("dpr_z")
    names.append("ccwm_z")
    names.append("joff_z")
    names.append("jdef_z")
    names.append("jnet_z")
    names.append("delta_mu_30d")
    names.append("delta_mu_last_event")
    names.append("delta_opr_z_30d")
    names.append("delta_ccwm_z_ema")
    names.append("form_matches_played")
    names.append("form_events_played")
    names.append("form_win_rate")
    names.append("form_win_rate_last10")
    names.append("form_margin_z_mean")
    names.append("form_margin_z_std")
    names.append("form_low_score_rate")
    names.append("sos_avg_opp_mu")
    names.append("sos_max_event_tier")
    names.append("org_avg_ts2_mu")
    names.append("org_team_count")
    names.append("pair_matches_together")
    names.append("skills_driver_z")
    names.append("skills_prog_z")
    names.append("skills_total_z")
    names.append("skills_total_norm")
    names.append("skills_has_skills")
    names.append("skills_has_prog")
    names.append("skills_prog_ratio")
    names.append("skills_events_count")
    names.append("skills_delta_z_last_event")
    names.append("skills_delta_z_30d")
    names.append("skills_progress_rate")
    names.append("skills_prev_season_total_z")
    if use_live:
        names.append("inevent_matches_played")
        names.append("inevent_win_rate")
        names.append("inevent_margin_mean")
        names.append("inevent_opr")
        names.append("inevent_dpr")
        names.append("inevent_ccwm")
        names.append("inevent_ema_margin")
        names.append("inevent_last3_wr")
        names.append("inevent_last3_low_rate")
    return names^


def load_team_data(season: String, use_live: Bool) raises -> TeamData:
    var m_df = DataFrame.read_csv("data/clean/" + season + "/matches.csv")
    var mf_df = DataFrame.read_csv("data/features/" + season + "/match_features.csv")
    var tf_df = DataFrame.read_csv("data/features/" + season + "/team_match_features.csv")
    var total = m_df.num_rows()
    if mf_df.num_rows() != total or tf_df.num_rows() != 4 * total:
        raise Error("Misaligned CSV row counts for " + season)

    var col_m_mid = m_df["match_id"]
    var col_m_winner = m_df["winner"]
    var col_m_elim = m_df["is_elim"]
    var col_m_margin = m_df["margin"]
    var col_mf_mid = mf_df["match_id"]
    var col_mf_prob = mf_df["ts2_red_win_prob"]
    var col_tf_mid = tf_df["match_id"]

    var keep = List[Int](capacity=total)
    for i in range(total):
        if col_m_winner.get_as_string(i) != "tie":
            keep.append(i)

    var n = len(keep)
    var tnames = team_feature_names(use_live)
    var d_t = len(tnames)
    var teams = List[Float32](length=n * 4 * d_t, fill=0.0)
    var ctx = List[Float32](length=n * D_CTX, fill=0.0)
    var ts2_logit = List[Float32](capacity=n)
    var margin_z = List[Float32](capacity=n)
    var y = List[Float32](capacity=n)
    var is_elim = List[Int](capacity=n)

    for r in range(n):
        var i = keep[r]
        var mid = col_m_mid.get_as_string(i)
        if col_mf_mid.get_as_string(i) != mid or col_tf_mid.get_as_string(i * 4) != mid:
            raise Error("match_id mismatch at row " + String(i))
        ts2_logit.append(Float32(logit(col_mf_prob.get_float64(i))))
        margin_z.append(Float32(col_m_margin.get_int64(i)))
        y.append(Float32(1.0) if col_m_winner.get_as_string(i) == "red" else Float32(0.0))
        is_elim.append(Int(col_m_elim.get_int64(i)))

    var ctx_cols = List[String]()
    ctx_cols.append("is_elim")
    ctx_cols.append("round_order")
    ctx_cols.append("event_tier")
    ctx_cols.append("season_day")
    ctx_cols.append("total_ts2_sigma_rms")
    for j in range(D_CTX):
        var col = mf_df[ctx_cols[j]]
        var is_int = False
        try:
            _ = col.get_float64(0)
        except:
            is_int = True
        if is_int:
            for r in range(n):
                ctx[r * D_CTX + j] = Float32(col.get_int64(keep[r]))
        else:
            for r in range(n):
                ctx[r * D_CTX + j] = Float32(col.get_float64(keep[r]))

    for j in range(d_t):
        var col = tf_df[tnames[j]]
        var is_int = False
        try:
            _ = col.get_float64(0)
        except:
            is_int = True
        if is_int:
            for r in range(n):
                var base = keep[r] * 4
                var dst = r * 4 * d_t + j
                for slot in range(4):
                    teams[dst + slot * d_t] = Float32(col.get_int64(base + slot))
        else:
            for r in range(n):
                var base = keep[r] * 4
                var dst = r * 4 * d_t + j
                for slot in range(4):
                    teams[dst + slot * d_t] = Float32(col.get_float64(base + slot))

    return TeamData(n, d_t, teams^, ctx^, ts2_logit^, margin_z^, y^, is_elim^)
