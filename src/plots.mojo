from std.python import Python, PythonObject
from molars import DataFrame


def py_floats(vals: List[Float64]) raises -> PythonObject:
    var out = Python.list()
    for i in range(len(vals)):
        _ = out.append(vals[i])
    return out^


def py_strings(vals: List[String]) raises -> PythonObject:
    var out = Python.list()
    for i in range(len(vals)):
        _ = out.append(vals[i])
    return out^


def calibration_bins(y: List[Float64], p: List[Float64], n_bins: Int = 10) -> Tuple[List[Float64], List[Float64]]:
    var ps = List[Float64](length=n_bins, fill=0.0)
    var ys = List[Float64](length=n_bins, fill=0.0)
    var cs = List[Int](length=n_bins, fill=0)
    for i in range(len(y)):
        var b = max(0, min(n_bins - 1, Int(p[i] * Float64(n_bins))))
        ps[b] += p[i]
        ys[b] += y[i]
        cs[b] += 1
    var xs = List[Float64]()
    var out_y = List[Float64]()
    for b in range(n_bins):
        if cs[b] >= 15:
            xs.append(ps[b] / Float64(cs[b]))
            out_y.append(ys[b] / Float64(cs[b]))
    return (xs^, out_y^)


def plot_learning_curves(plt: PythonObject) raises:
    var names = List[String]()
    names.append("pushback_preevent")
    names.append("pushback_live")
    names.append("override_preevent")
    names.append("override_live")

    var titles = List[String]()
    titles.append("Push Back (Pre-Event)")
    titles.append("Push Back (Live)")
    titles.append("Override (Pre-Event)")
    titles.append("Override (Live)")

    var fig_axes = plt.subplots(2, 2, figsize=Python.tuple(10.5, 7.2))
    var fig = fig_axes[0]
    var axes = fig_axes[1]

    for idx in range(4):
        var ax = axes[idx // 2][idx % 2]
        var df = DataFrame.read_csv("models/nn_tuned_history_" + names[idx] + ".csv")
        var n = df.num_rows()
        var ep = List[Float64](capacity=n)
        var tr = List[Float64](capacity=n)
        var va = List[Float64](capacity=n)
        var c_ep = df["epoch"]
        var c_tr = df["train_ll"]
        var c_va = df["val_ll"]
        var best_i = 0
        for i in range(n):
            ep.append(Float64(c_ep.get_int64(i)))
            tr.append(c_tr.get_float64(i))
            var v = c_va.get_float64(i)
            va.append(v)
            if v < va[best_i]:
                best_i = i

        _ = ax.plot(py_floats(ep), py_floats(tr), color="#2b6cb0", marker="o", markersize=4, linewidth=2, label="Train")
        _ = ax.plot(py_floats(ep), py_floats(va), color="#dd6b20", marker="s", markersize=4, linewidth=2, label="Val")
        _ = ax.axvline(ep[best_i], color="#4a5568", linestyle="--", linewidth=1.1, label="Best ep " + String(Int(ep[best_i])))
        _ = ax.set_title(titles[idx], fontsize=10.5)
        _ = ax.set_xlabel("Epoch")
        _ = ax.set_ylabel("Log-Loss")
        _ = ax.grid(alpha=0.3)
        _ = ax.legend(frameon=False, fontsize=8.5)

    _ = fig.tight_layout()
    _ = fig.savefig("plots/learning_curves.png", dpi=150, bbox_inches="tight")
    _ = plt.close(fig)


def plot_calibration(plt: PythonObject) raises:
    var pb_df = DataFrame.read_csv("models/nn_ens_val_preds_pushback_live.csv")
    var ov_df = DataFrame.read_csv("models/nn_ens_val_preds_override_live.csv")

    var pb_y = List[Float64](capacity=pb_df.num_rows())
    var pb_nn = List[Float64](capacity=pb_df.num_rows())
    var pb_ts = List[Float64](capacity=pb_df.num_rows())
    var p_red = List[Float64]()
    var p_blue = List[Float64]()
    var c_py = pb_df["y_true"]
    var c_pnn = pb_df["p_nn"]
    var c_pts = pb_df["p_ts2"]
    for i in range(pb_df.num_rows()):
        var yi = Float64(c_py.get_int64(i))
        var pn = c_pnn.get_float64(i)
        pb_y.append(yi)
        pb_nn.append(pn)
        pb_ts.append(c_pts.get_float64(i))
        if yi == 1.0:
            p_red.append(pn)
        else:
            p_blue.append(pn)

    var ov_y = List[Float64](capacity=ov_df.num_rows())
    var ov_nn = List[Float64](capacity=ov_df.num_rows())
    var ov_ts = List[Float64](capacity=ov_df.num_rows())
    var c_oy = ov_df["y_true"]
    var c_onn = ov_df["p_nn"]
    var c_ots = ov_df["p_ts2"]
    for i in range(ov_df.num_rows()):
        ov_y.append(Float64(c_oy.get_int64(i)))
        ov_nn.append(c_onn.get_float64(i))
        ov_ts.append(c_ots.get_float64(i))

    var pb_nn_c = calibration_bins(pb_y, pb_nn)
    var pb_ts_c = calibration_bins(pb_y, pb_ts)
    var ov_nn_c = calibration_bins(ov_y, ov_nn)
    var ov_ts_c = calibration_bins(ov_y, ov_ts)

    var fig_axes = plt.subplots(1, 2, figsize=Python.tuple(12.0, 4.6))
    var fig = fig_axes[0]
    var ax1 = fig_axes[1][0]
    var ax2 = fig_axes[1][1]

    var diag = List[Float64]()
    diag.append(0.0)
    diag.append(1.0)
    _ = ax1.plot(py_floats(diag), py_floats(diag), color="#4a5568", linestyle="--", linewidth=1.1, label="Ideal")
    _ = ax1.plot(py_floats(pb_nn_c[0]), py_floats(pb_nn_c[1]), color="#2b6cb0", marker="o", linewidth=2, label="Push Back NN")
    _ = ax1.plot(py_floats(pb_ts_c[0]), py_floats(pb_ts_c[1]), color="#63b3ed", marker="s", linestyle=":", linewidth=1.6, label="Push Back TS2")
    _ = ax1.plot(py_floats(ov_nn_c[0]), py_floats(ov_nn_c[1]), color="#dd6b20", marker="o", linewidth=2, label="Override NN")
    _ = ax1.plot(py_floats(ov_ts_c[0]), py_floats(ov_ts_c[1]), color="#f6ad55", marker="s", linestyle=":", linewidth=1.6, label="Override TS2")
    _ = ax1.set_xlabel("Predicted Win Prob")
    _ = ax1.set_ylabel("Empirical Win Rate")
    _ = ax1.set_title("Calibration (Live)")
    _ = ax1.grid(alpha=0.3)
    _ = ax1.legend(frameon=False, fontsize=8.5)

    _ = ax2.hist(py_floats(p_blue), bins=30, density=True, alpha=0.55, color="#3182ce", label="Blue Won")
    _ = ax2.hist(py_floats(p_red), bins=30, density=True, alpha=0.55, color="#e53e3e", label="Red Won")
    _ = ax2.axvline(0.5, color="#4a5568", linestyle="--", linewidth=1.0)
    _ = ax2.set_xlabel("Predicted P(Red Wins)")
    _ = ax2.set_ylabel("Density")
    _ = ax2.set_title("Win Prob Separation (Push Back)")
    _ = ax2.grid(alpha=0.3)
    _ = ax2.legend(frameon=False, fontsize=9)

    _ = fig.tight_layout()
    _ = fig.savefig("plots/calibration.png", dpi=150, bbox_inches="tight")
    _ = plt.close(fig)


def plot_comparison(plt: PythonObject) raises:
    var df = DataFrame.read_csv("models/improvement_summary.csv")
    var c_m = df["model"]
    var c_acc = df["acc"]
    var c_brier = df["brier"]

    var hgb_acc = List[Float64]()
    var nn_acc = List[Float64]()
    var ens_acc = List[Float64]()
    var hgb_br = List[Float64]()
    var nn_br = List[Float64]()
    var ens_br = List[Float64]()
    for i in range(df.num_rows()):
        var mdl = c_m.get_as_string(i)
        var acc = c_acc.get_float64(i) * 100.0
        var br = c_brier.get_float64(i)
        if mdl == "HGB":
            hgb_acc.append(acc)
            hgb_br.append(br)
        elif mdl == "NN":
            nn_acc.append(acc)
            nn_br.append(br)
        elif mdl == "Ensemble":
            ens_acc.append(acc)
            ens_br.append(br)

    var labels = List[String]()
    labels.append("Push Back\nPre-Event")
    labels.append("Push Back\nLive")
    labels.append("Override\nPre-Event")
    labels.append("Override\nLive")

    var x0 = List[Float64]()
    var x1 = List[Float64]()
    var x2 = List[Float64]()
    var ticks = List[Float64]()
    var w = 0.25
    for i in range(4):
        ticks.append(Float64(i))
        x0.append(Float64(i) - w)
        x1.append(Float64(i))
        x2.append(Float64(i) + w)

    var fig_axes = plt.subplots(1, 2, figsize=Python.tuple(11.8, 4.6))
    var fig = fig_axes[0]
    var ax1 = fig_axes[1][0]
    var ax2 = fig_axes[1][1]

    _ = ax1.bar(py_floats(x0), py_floats(hgb_acc), width=w, color="#718096", label="HGB")
    _ = ax1.bar(py_floats(x1), py_floats(nn_acc), width=w, color="#2b6cb0", label="Siamese NN")
    _ = ax1.bar(py_floats(x2), py_floats(ens_acc), width=w, color="#38a169", label="Ensemble")
    _ = ax1.set_xticks(py_floats(ticks))
    _ = ax1.set_xticklabels(py_strings(labels), fontsize=9.5)
    _ = ax1.set_ylim(74.0, 81.0)
    _ = ax1.set_ylabel("Accuracy (%)")
    _ = ax1.set_title("Validation Accuracy")
    _ = ax1.grid(axis="y", alpha=0.3)
    _ = ax1.legend(frameon=False, fontsize=8.5)

    _ = ax2.bar(py_floats(x0), py_floats(hgb_br), width=w, color="#718096", label="HGB")
    _ = ax2.bar(py_floats(x1), py_floats(nn_br), width=w, color="#2b6cb0", label="Siamese NN")
    _ = ax2.bar(py_floats(x2), py_floats(ens_br), width=w, color="#38a169", label="Ensemble")
    _ = ax2.set_xticks(py_floats(ticks))
    _ = ax2.set_xticklabels(py_strings(labels), fontsize=9.5)
    _ = ax2.set_ylim(0.130, 0.175)
    _ = ax2.set_ylabel("Brier Score (lower is better)")
    _ = ax2.set_title("Brier Score")
    _ = ax2.grid(axis="y", alpha=0.3)
    _ = ax2.legend(frameon=False, fontsize=8.5)

    _ = fig.tight_layout()
    _ = fig.savefig("plots/model_comparison.png", dpi=150, bbox_inches="tight")
    _ = plt.close(fig)


def main() raises:
    var os_mod = Python.import_module("os")
    _ = os_mod.makedirs("plots", exist_ok=True)
    var mpl = Python.import_module("matplotlib")
    _ = mpl.use("Agg")
    var plt = Python.import_module("matplotlib.pyplot")

    plot_learning_curves(plt)
    plot_calibration(plt)
    plot_comparison(plt)
    print("Saved plots: learning_curves.png, calibration.png, model_comparison.png")
