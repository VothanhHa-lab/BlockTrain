"""U-Attention huấn luyện đầu-cuối (end-to-end) – cách 1 và 2 cho bài 1.

Trong bản 03/11, U-Attention chỉ gắn vào lúc suy luận lên trọng số của CNN–BiGRU–Attention đã huấn luyện
không có nó (lệch huấn luyện/suy luận). Ở đây độ biến thiên MC u_t được tính NGAY TRONG lúc huấn luyện:
mỗi bước huấn luyện lấy K_train biểu diễn ngẫu nhiên (dropout bật), tính trung bình z̄_t và u_t, rồi

  gate = "u0"    : alpha~ = alpha                       (đối chứng: cùng cách huấn luyện, không dùng u)
  gate = "learn" : alpha~ = alpha * exp(gamma * u)       (gamma là tham số học, khởi tạo 0; cách 2)
  gate = "hard"  : alpha~ = alpha * (1 - u)             (U-Attention gốc, nay huấn luyện đầu-cuối)

alpha = softmax(v^T tanh(W z̄_t + b)); c = sum_t alpha^_t z̄_t; đầu ra sigmoid. Kiến trúc nhánh, dropout,
L2, độ rộng giống hệt pipeline.py. Suy luận: tất định (dropout tắt => u = 0) hoặc MC với K lần.
"""
import numpy as np
import pipeline as P

tf = P.tf


class UAE2E(tf.keras.Model):
    def __init__(self, gate="learn", k_train=3, window=P.T, n_feat=8, **kw):
        super().__init__(**kw)
        self.gate, self.k_train = gate, int(k_train)
        inp = tf.keras.Input(shape=(window, n_feat))
        z = tf.keras.layers.Concatenate(axis=-1)([P._cnn_branch(inp), P._gru_branch(inp)])
        self.rep = tf.keras.Model(inp, z, name="rep")
        self.att = P.TemporalAttention(P.WIDTH, name="attention")
        self.hd = tf.keras.layers.Dense(P.WIDTH, activation="relu", kernel_regularizer=P._reg(), name="head_dense")
        self.hdrop = P.MCDropout(P.DROPOUT, name="head_dropout")
        self.hout = tf.keras.layers.Dense(1, activation="sigmoid", name="probability")
        self.gamma = self.add_weight(name="gamma", shape=(), initializer="zeros", trainable=(gate == "learn"))
        self.k_eval = 1

    def _mc_layers(self):
        return [l for l in self.rep.layers if isinstance(l, P.MCDropout)] + [self.hdrop]

    def set_mc(self, on):
        for l in self._mc_layers():
            l.mc = bool(on)

    def context(self, x, training=None, K=None):
        K = K or (self.k_train if training else self.k_eval)
        zs = tf.stack([self.rep(x, training=training) for _ in range(K)], 0)        # [K,B,T',d]
        zbar = tf.reduce_mean(zs, 0)
        if K > 1:
            u_raw = tf.reduce_sum(tf.reduce_sum((zs - zbar[None]) ** 2, -1), 0) / (K - 1)
            umin = tf.reduce_min(u_raw, 1, keepdims=True)
            umax = tf.reduce_max(u_raw, 1, keepdims=True)
            u = (u_raw - umin) / (umax - umin + P.EPS)
        else:
            u = tf.zeros(tf.shape(zbar)[:2])
        if not self.att.built:
            self.att.build(zbar.shape)
        alpha = self.att.scores(zbar)
        if self.gate == "learn":
            g = alpha * tf.exp(self.gamma * u)
        elif self.gate == "hard":
            g = alpha * (1.0 - u)
        else:
            g = alpha
        ah = g / (tf.reduce_sum(g, 1, keepdims=True) + P.EPS)
        return tf.reduce_sum(zbar * ah[..., None], 1)

    def call(self, x, training=None):
        c = self.context(x, training=training)
        return self.hout(self.hdrop(self.hd(c), training=training))


def build(gate, k_train=3, lr=P.LR):
    m = UAE2E(gate=gate, k_train=k_train)
    m(tf.zeros((2, P.T, 8)))
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=tf.keras.losses.BinaryCrossentropy())
    return m


def train(m, Xtr, ytr, Xva, yva, batch=32, epochs=100, patience=10):
    m.set_mc(False)
    m.k_eval = 1
    out = P.train_model(m, Xtr, ytr, Xva, yva, batch=batch, epochs=epochs, patience=patience, verbose=0)
    out["gamma"] = float(m.gamma.numpy())
    return out


def predict_det(m, X, batch=1024):
    m.set_mc(False)
    m.k_eval = 1
    return m.predict(X, batch_size=batch, verbose=0).reshape(-1).astype(np.float64)


def predict_mc(m, X, K=P.MC_K, seed=0, batch=None):
    """K biểu diễn ngẫu nhiên -> u -> cổng; K lần qua đầu phân loại. Trả về (mean, var)."""
    batch = batch or max(100, int(10000 // K))
    tf.random.set_seed(int(seed))
    m.set_mc(True)
    pm, pv = [], []
    for i in range(0, len(X), batch):
        xb = tf.constant(X[i:i + batch])
        c = m.context(xb, training=False, K=K)
        ps = tf.stack([m.hout(m.hdrop(m.hd(c), training=False)) for _ in range(K)], 0)[..., 0]
        pbar = tf.reduce_mean(ps, 0)
        pm.append(pbar.numpy())
        pv.append((tf.reduce_sum((ps - pbar[None]) ** 2, 0) / (K - 1)).numpy())
    m.set_mc(False)
    return np.concatenate(pm).astype(np.float64), np.concatenate(pv).astype(np.float64)
