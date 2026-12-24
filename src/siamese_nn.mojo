from std.math import log, sqrt
from std.random import seed as rand_seed

import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, Symbol, Tensor, TensorShape, dtype
from magma.nn import Module, optim

from data import D_CTX, TeamData, load_team_data
from metrics import eval_subset, fmt4, fmt_metrics, fmt_pct, sigmoid

comptime BATCH_SIZE = 256
comptime D_HIDDEN = 96
comptime D_EMB = 48
comptime D_PREEVENT = 41
comptime D_LIVE = 50
comptime DROPOUT_P = 0.25
comptime WEIGHT_DECAY = 2e-2
comptime MARGIN_LOSS_WEIGHT = 0.25


def standardize(mut data: TeamData, n_train: Int):
    var d_t = data.d_team
    var t_cnt = Float64(n_train * 4)
    for j in range(d_t):
        var s = 0.0
        var s2 = 0.0
        for m in range(n_train):
            for slot in range(4):
                var v = Float64(data.teams[(m * 4 + slot) * d_t + j])
                s += v
                s2 += v * v
        var mean = s / t_cnt
        var std = sqrt(max(1e-8, s2 / t_cnt - mean * mean))
        for m in range(data.n_matches):
            for slot in range(4):
                var idx = (m * 4 + slot) * d_t + j
                var z = max(-8.0, min(8.0, (Float64(data.teams[idx]) - mean) / std))
                data.teams[idx] = Float32(z)

    var c_cnt = Float64(n_train)
    for j in range(D_CTX):
        var s = 0.0
        var s2 = 0.0
        for m in range(n_train):
            var v = Float64(data.ctx[m * D_CTX + j])
            s += v
            s2 += v * v
        var mean = s / c_cnt
        var std = sqrt(max(1e-8, s2 / c_cnt - mean * mean))
        for m in range(data.n_matches):
            var idx = m * D_CTX + j
            var z = max(-8.0, min(8.0, (Float64(data.ctx[idx]) - mean) / std))
            data.ctx[idx] = Float32(z)

    var m_sq = 0.0
    for m in range(n_train):
        var mv = Float64(data.margin_z[m])
        m_sq += mv * mv
    var m_std = sqrt(max(1.0, m_sq / c_cnt))
    for m in range(data.n_matches):
        data.margin_z[m] = Float32(max(-4.0, min(4.0, Float64(data.margin_z[m]) / m_std)))


struct TeamEncoder(Copyable, Module, Movable):
    var fc1: nn.Linear
    var ln1: nn.LayerNorm
    var drop1: nn.Dropout
    var fc2: nn.Linear
    var ln2: nn.LayerNorm

    def __init__(out self, d_in: Int):
        self.fc1 = nn.Linear(d_in, D_HIDDEN)
        self.ln1 = nn.LayerNorm(D_HIDDEN)
        self.drop1 = nn.Dropout(DROPOUT_P)
        self.fc2 = nn.Linear(D_HIDDEN, D_EMB)
        self.ln2 = nn.LayerNorm(D_EMB)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = self.drop1(g, F.silu(g, self.ln1(g, self.fc1(g, x))))
        return F.silu(g, self.ln2(g, self.fc2(g, h)))


struct ScorerTrunk(Copyable, Module, Movable):
    var fc1: nn.Linear
    var ln1: nn.LayerNorm
    var drop1: nn.Dropout

    def __init__(out self, d_in: Int):
        self.fc1 = nn.Linear(d_in, D_HIDDEN)
        self.ln1 = nn.LayerNorm(D_HIDDEN)
        self.drop1 = nn.Dropout(DROPOUT_P)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        return self.drop1(g, F.silu(g, self.ln1(g, self.fc1(g, x))))


def aggregate_alliance(mut g: Graph, e1: Symbol, e2: Symbol) -> Symbol:
    var sum_a = g.add(e1, e2)
    var d_a = g.sub(e1, e2)
    var max_a = g.add(e2, F.relu(g, d_a))
    var min_a = g.sub(e1, F.relu(g, d_a))
    var abs_a = g.add(F.relu(g, d_a), F.relu(g, g.sub(e2, e1)))
    return g.concat(sum_a, max_a, min_a, abs_a, dim=1)


def build_graph(d_team: Int) -> Graph:
    var g = Graph()
    var r1 = g.input(TensorShape(BATCH_SIZE, d_team))
    var r2 = g.input(TensorShape(BATCH_SIZE, d_team))
    var b1 = g.input(TensorShape(BATCH_SIZE, d_team))
    var b2 = g.input(TensorShape(BATCH_SIZE, d_team))
    var ctx = g.input(TensorShape(BATCH_SIZE, D_CTX))
    var ts_logit = g.input(TensorShape(BATCH_SIZE, 1))
    var y = g.input(TensorShape(BATCH_SIZE, 1))
    var margin_z = g.input(TensorShape(BATCH_SIZE, 1))

    var enc = TeamEncoder(d_team)
    var hr = aggregate_alliance(g, enc(g, r1), enc(g, r2))
    var hb = aggregate_alliance(g, enc(g, b1), enc(g, b2))

    var trunk = ScorerTrunk(4 * D_EMB * 2 + D_CTX)
    var win_head = nn.Linear(D_HIDDEN, 1)
    var margin_head = nn.Linear(D_HIDDEN, 1)
    var h_rb = trunk(g, g.concat(g.sub(hr, hb), g.add(hr, hb), ctx, dim=1))
    var h_br = trunk(g, g.concat(g.sub(hb, hr), g.add(hr, hb), ctx, dim=1))

    var logit_nn = g.mul(g.sub(win_head(g, h_rb), win_head(g, h_br)), 0.5)
    var pred_margin = g.mul(g.sub(margin_head(g, h_rb), margin_head(g, h_br)), 0.5)

    var skip = nn.Linear(1, 1, bias=False)
    var logits = g.add(logit_nn, skip(g, ts_logit))
    g.out(logits)

    var loss_win = F.binary_cross_entropy_with_logits(g, logits, y)
    var loss_margin = F.mse_loss(g, pred_margin, margin_z)
    g.loss(g.add(loss_win, g.mul(loss_margin, MARGIN_LOSS_WEIGHT)))
    g.compile()
    return g^


def pack_batch(
    data: TeamData,
    order: List[Int],
    offset: Int,
    count: Int,
    mut r1: Tensor[dtype],
    mut r2: Tensor[dtype],
    mut b1: Tensor[dtype],
    mut b2: Tensor[dtype],
    mut ctx: Tensor[dtype],
    mut ts_l: Tensor[dtype],
    mut y: Tensor[dtype],
    mut m_z: Tensor[dtype],
):
    var d_t = data.d_team
    for bi in range(BATCH_SIZE):
        if bi < count:
            var m = order[offset + bi]
            for j in range(d_t):
                r1[bi * d_t + j] = data.teams[(m * 4 + 0) * d_t + j]
                r2[bi * d_t + j] = data.teams[(m * 4 + 1) * d_t + j]
                b1[bi * d_t + j] = data.teams[(m * 4 + 2) * d_t + j]
                b2[bi * d_t + j] = data.teams[(m * 4 + 3) * d_t + j]
            for j in range(D_CTX):
                ctx[bi * D_CTX + j] = data.ctx[m * D_CTX + j]
            ts_l[bi] = data.ts2_logit[m]
            m_z[bi] = data.margin_z[m]
            y[bi] = data.y[m]
        else:
            for j in range(d_t):
                r1[bi * d_t + j] = 0.0
                r2[bi * d_t + j] = 0.0
                b1[bi * d_t + j] = 0.0
                b2[bi * d_t + j] = 0.0
            for j in range(D_CTX):
                ctx[bi * D_CTX + j] = 0.0
            ts_l[bi] = 0.0
            m_z[bi] = 0.0
            y[bi] = 0.0


def shuffle(mut arr: List[Int], mut state: UInt64):
    for i in range(len(arr) - 1, 0, -1):
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        var j = Int(state % UInt64(i + 1))
        var tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp


def run_stage[g: Graph](
    mut model: nn.Model[g],
    data: TeamData,
    mut tr_order: List[Int],
    va_order: List[Int],
    y_val: List[Float64],
    mut r1: Tensor[dtype],
    mut r2: Tensor[dtype],
    mut b1: Tensor[dtype],
    mut b2: Tensor[dtype],
    mut ctx: Tensor[dtype],
    mut ts_l: Tensor[dtype],
    mut y: Tensor[dtype],
    mut m_z: Tensor[dtype],
    mut rng_state: UInt64,
    lr: Float64,
    max_epochs: Int,
    patience: Int,
    mut total_ep: Int,
    mut best_ll: Float64,
    mut best_ep: Int,
    mut best_logits: List[Float64],
    mut best_seed_ll: Float64,
    ckpt_path: String,
    mut hist_csv: String,
) raises:
    var n_train = len(tr_order)
    var n_val = len(va_order)
    var n_tr_batches = n_train // BATCH_SIZE
    var n_va_batches = (n_val + BATCH_SIZE - 1) // BATCH_SIZE
    var opt = optim.AdamW[g](model.parameters, lr=lr, weight_decay=WEIGHT_DECAY)
    var wait = 0

    for _ in range(max_epochs):
        total_ep += 1
        shuffle(tr_order, rng_state)
        model.train()
        var tr_sum = 0.0
        for b in range(n_tr_batches):
            pack_batch(data, tr_order, b * BATCH_SIZE, BATCH_SIZE, r1, r2, b1, b2, ctx, ts_l, y, m_z)
            var loss = model.forward(r1, r2, b1, b2, ctx, ts_l, y, m_z)[0]
            tr_sum += Float64(loss[0])
            opt.zero_grad()
            model.backward()
            opt.step()

        model.eval()
        var cur_logits = List[Float64](capacity=n_val)
        var va_ll_sum = 0.0
        var va_ok = 0
        for b in range(n_va_batches):
            var off = b * BATCH_SIZE
            var cnt = min(BATCH_SIZE, n_val - off)
            pack_batch(data, va_order, off, cnt, r1, r2, b1, b2, ctx, ts_l, y, m_z)
            var out = model.inference(r1, r2, b1, b2, ctx, ts_l, y, m_z)[0].copy()
            for bi in range(cnt):
                var lg = Float64(out[bi])
                cur_logits.append(lg)
                var prob = max(1e-6, min(1.0 - 1e-6, sigmoid(lg)))
                var yi = y_val[off + bi]
                va_ll_sum -= yi * log(prob) + (1.0 - yi) * log(1.0 - prob)
                if (prob >= 0.5 and yi == 1.0) or (prob < 0.5 and yi == 0.0):
                    va_ok += 1

        var tr_ll = tr_sum / Float64(max(1, n_tr_batches))
        var va_ll = va_ll_sum / Float64(n_val)
        var va_acc = Float64(va_ok) / Float64(n_val)
        hist_csv += String(total_ep) + "," + String(tr_ll) + "," + String(va_ll) + "," + String(va_acc) + "\n"

        if va_ll < best_ll:
            best_ll = va_ll
            best_ep = total_ep
            best_logits = cur_logits.copy()
            wait = 0
            if va_ll < best_seed_ll:
                model.save_safetensors(ckpt_path)
        else:
            wait += 1
        if wait >= patience:
            break


def run_benchmark[d_team: Int](season: String, tag: String, use_live: Bool, train_frac: Float64) raises:
    var run_name = season + "_" + tag
    var data = load_team_data(season, use_live)
    var n_train = Int(Float64(data.n_matches) * train_frac)
    var n_val = data.n_matches - n_train
    standardize(data, n_train)

    var tr_order = List[Int](capacity=n_train)
    for i in range(n_train):
        tr_order.append(i)
    var va_order = List[Int](capacity=n_val)
    var y_val = List[Float64](capacity=n_val)
    var elim_val = List[Int](capacity=n_val)
    for i in range(n_val):
        va_order.append(n_train + i)
        y_val.append(Float64(data.y[n_train + i]))
        elim_val.append(data.is_elim[n_train + i])

    var seeds = List[Int]()
    seeds.append(42)
    seeds.append(137)
    seeds.append(999)

    var ens_logits = List[Float64](length=n_val, fill=0.0)
    var r1 = Tensor[dtype](BATCH_SIZE, d_team)
    var r2 = Tensor[dtype](BATCH_SIZE, d_team)
    var b1 = Tensor[dtype](BATCH_SIZE, d_team)
    var b2 = Tensor[dtype](BATCH_SIZE, d_team)
    var ctx = Tensor[dtype](BATCH_SIZE, D_CTX)
    var ts_l = Tensor[dtype](BATCH_SIZE, 1)
    var y = Tensor[dtype](BATCH_SIZE, 1)
    var m_z = Tensor[dtype](BATCH_SIZE, 1)

    var best_seed_ll = 1e9
    var best_seed_hist = String("")
    var ckpt_path = "models/siamese_" + run_name + ".safetensors"

    print("\n" + run_name + " (train=" + String(n_train) + ", val=" + String(n_val) + ", d=" + String(d_team) + ")")
    for si in range(len(seeds)):
        var sd = seeds[si]
        rand_seed(sd)
        comptime g = build_graph(d_team)
        var model = nn.Model[g]()
        model.set_seed(UInt64(sd))

        var rng_state: UInt64 = UInt64(123456789 + sd * 1009)
        var total_ep = 0
        var best_ll = 1e9
        var best_ep = 0
        var best_logits = List[Float64](capacity=n_val)
        var hist_csv = String("epoch,train_ll,val_ll,val_acc\n")

        run_stage[g](model, data, tr_order, va_order, y_val, r1, r2, b1, b2, ctx, ts_l, y, m_z, rng_state, 1e-3, 10, 3, total_ep, best_ll, best_ep, best_logits, best_seed_ll, ckpt_path, hist_csv)
        run_stage[g](model, data, tr_order, va_order, y_val, r1, r2, b1, b2, ctx, ts_l, y, m_z, rng_state, 2e-4, 6, 3, total_ep, best_ll, best_ep, best_logits, best_seed_ll, ckpt_path, hist_csv)

        if best_ll < best_seed_ll:
            best_seed_ll = best_ll
            best_seed_hist = hist_csv
        for i in range(n_val):
            ens_logits[i] += best_logits[i] / Float64(len(seeds))
        print("  seed " + String(sd) + ": ep=" + String(best_ep) + " ll=" + fmt4(best_ll))

    var p_ens = List[Float64](capacity=n_val)
    var preds_csv = String("y_true,is_elim,p_nn,p_ts2\n")
    for i in range(n_val):
        var pe = sigmoid(ens_logits[i])
        var pt = sigmoid(Float64(data.ts2_logit[n_train + i]))
        p_ens.append(pe)
        preds_csv += String(Int(y_val[i])) + "," + String(elim_val[i]) + "," + String(pe) + "," + String(pt) + "\n"

    with open("models/nn_tuned_history_" + run_name + ".csv", "w") as fh:
        fh.write(best_seed_hist)
    with open("models/nn_ens_val_preds_" + run_name + ".csv", "w") as fp:
        fp.write(preds_csv)

    var ma = eval_subset("ALL", y_val, p_ens, elim_val, -1)
    var mq = eval_subset("QUAL", y_val, p_ens, elim_val, 0)
    var me = eval_subset("ELIM", y_val, p_ens, elim_val, 1)
    print("  3-seed | " + fmt_metrics("ALL", ma) + " | qual=" + fmt_pct(mq[0]) + " | elim=" + fmt_pct(me[0]))


def main() raises:
    run_benchmark[D_PREEVENT]("pushback", "preevent", False, 0.80)
    run_benchmark[D_LIVE]("pushback", "live", True, 0.80)
    run_benchmark[D_PREEVENT]("override", "preevent", False, 0.75)
    run_benchmark[D_LIVE]("override", "live", True, 0.75)
