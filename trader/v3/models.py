"""
Every v3 design behind one interface:

    design = make(name)
    design.fit(panel, fold)              # train on fold.train, early-stop on fold.val
    scores = design.predict(panel, index)  # [len(index), ticker], NaN where no stock

The neural nets learn one day at a time. 
- Ranking that day's stocks against each other. 
- Each net is trained from several random starts (seeds).
- Their scores are put on the same scale, and averaged
"""

import time

import numpy as np

from trader.v3 import spec


def _zscore_rows(a):
    mu = np.nanmean(a, axis=1, keepdims=True)
    sd = np.nanstd(a, axis=1, keepdims=True)
    return (a - mu) / np.where(sd > 0, sd, 1.0)


def _rows(panel, index):
    """Flattened training rows on dates index: features, rank target, date of each row."""
    X, y, day = [], [], []
    for i in index:
        ok = panel.valid[i] & ~np.isnan(panel.y[i])
        X.append(panel.X[i][ok]); y.append(panel.y[i][ok]); day.append(np.full(ok.sum(), i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(day)


def _blank_invalid(panel, index, scores):
    return np.where(panel.valid[index], scores, np.nan)


class Naive:
    """
    A simple rule with no learning, as a bar for the trained models to beat.

    reversal: last month's losers bounce back.
    momentum: the past year's winners, skipping the latest month, keep winning.

    The scores are already in panel.naive, so fit does nothing.
    """
    fitted = False

    def __init__(self, name):
        self.name, self.info = name, {}

    def fit(self, panel, fold):
        return self

    def predict(self, panel, index):
        return panel.naive[self.name][index]


class Ridge:
    fitted = True

    def __init__(self):
        self.info = {}

    def fit(self, panel, fold):
        from sklearn.linear_model import Ridge as SkRidge
        X, y, _ = _rows(panel, fold.train)
        self.model = SkRidge(alpha=spec.RIDGE_ALPHA).fit(X, y)
        self.info = {'n_train_rows': int(len(y))}
        return self

    def predict(self, panel, index):
        N, F = panel.X.shape[1:]
        out = self.model.predict(panel.X[index].reshape(-1, F)).reshape(len(index), N)
        return _blank_invalid(panel, index, out)


class LambdaRank:
    """
    Decision trees that learn to put each day's stocks in the right order.

    Each stock is graded 0 (worst fifth that day) to 4 (best fifth). The trees
    learn to rank high grades above low ones, and mistakes near the top cost most.
    """
    fitted = True

    def __init__(self):
        self.info = {}

    @staticmethod
    def _query(panel, index):
        X, y, day = _rows(panel, index)
        grade = np.clip(np.floor((y + 1) / 2 * spec.LAMBDARANK_GRADES), 0,
                        spec.LAMBDARANK_GRADES - 1).astype(int)
        _, sizes = np.unique(day, return_counts=True)   # rows are already grouped by date
        return X, grade, sizes

    def fit(self, panel, fold):
        import lightgbm as lgb
        Xt, gt, qt = self._query(panel, fold.train)
        Xv, gv, qv = self._query(panel, fold.val)
        self.models, its = [], []
        for seed in spec.SEEDS:
            m = lgb.LGBMRanker(objective='lambdarank', random_state=seed, **spec.LAMBDARANK)
            m.fit(Xt, gt, group=qt, eval_set=[(Xv, gv)], eval_group=[qv],
                  callbacks=[lgb.early_stopping(spec.LAMBDARANK_EARLY_STOP, verbose=False)])
            self.models.append(m)
            its.append(int(m.best_iteration_))
        self.info = {'best_iterations': its, 'n_train_rows': int(len(gt))}
        return self

    def predict(self, panel, index):
        N, F = panel.X.shape[1:]
        flat = panel.X[index].reshape(-1, F)
        runs = [_zscore_rows(_blank_invalid(panel, index, m.predict(flat).reshape(len(index), N)))
                for m in self.models]
        return np.mean(runs, axis=0)


# ---------------------------------------------------------------------------
# Neural designs
# ---------------------------------------------------------------------------

def masked_mse(pred, y, mask):
    import tensorflow as tf
    m = tf.cast(mask, pred.dtype)
    err = tf.square(pred - tf.where(mask, y, 0.0)) * m
    return tf.reduce_sum(err) / tf.maximum(tf.reduce_sum(m), 1.0)


def listnet(pred, y, mask, k=spec.LISTNET_K):
    """
    ListNet loss: how far the net's ranking is from the real one, averaged over days.

    Real and predicted scores are each turned into weights, then compared. 
    - The best stocks get the biggest shares, so mistakes there cost most.
    - A higher k focuses more on the top.
    """
    import tensorflow as tf
    big_neg = tf.constant(-1e9, pred.dtype)
    p_true = tf.nn.softmax(tf.where(mask, k * tf.where(mask, y, 0.0), big_neg), axis=-1)
    log_q = tf.nn.log_softmax(tf.where(mask, pred, big_neg), axis=-1)
    per_list = -tf.reduce_sum(tf.where(mask, p_true * log_q, 0.0), axis=-1)
    has = tf.reduce_any(mask, axis=-1)
    return tf.reduce_sum(tf.where(has, per_list, 0.0)) / tf.maximum(
        tf.reduce_sum(tf.cast(has, pred.dtype)), 1.0)


class Neural:
    """
    The four neural nets which can be an MLP or an LSTM 
    - They each come with squared error or ListNet.

    MLP: sees today's features only.
    LSTM: sees the last 21 days of features, in order.

    Both also get the stock's sector.
    """
    fitted = True

    def __init__(self, kind, loss):
        assert kind in ('mlp', 'lstm') and loss in ('mse', 'listnet')
        self.kind, self.loss_name, self.info = kind, loss, {}

    def _x(self, panel, i):
        return panel.sequence(i) if self.kind == 'lstm' else panel.flat(i)

    def _net(self, panel, seed):
        import tensorflow as tf
        from tensorflow.keras import layers
        tf.keras.utils.set_random_seed(seed)
        F = panel.X.shape[2]
        x_in = layers.Input((spec.WINDOW, F) if self.kind == 'lstm' else (F,))
        s_in = layers.Input((), dtype='int32')
        if self.kind == 'lstm':
            h = layers.LSTM(spec.LSTM_UNITS, dropout=spec.DROPOUT)(x_in)
        else:
            h = x_in
            for units in spec.MLP_HIDDEN:
                h = layers.Dropout(spec.DROPOUT)(layers.Dense(units, activation='relu')(h))
        e = layers.Embedding(len(panel.sector_names), spec.SECTOR_DIM)(s_in)
        out = layers.Dense(1)(layers.Concatenate()([h, e]))
        return tf.keras.Model([x_in, s_in], out)

    def _loss(self, pred, y, mask):
        return masked_mse(pred, y, mask) if self.loss_name == 'mse' else listnet(pred, y, mask)

    def _fit_one(self, panel, fold, seed):
        import tensorflow as tf
        net = self._net(panel, seed)
        opt = tf.keras.optimizers.Adam(spec.LEARNING_RATE)
        sector = tf.constant(panel.sector, tf.int32)
        N = len(panel.tickers)

        def target(i):
            mask = panel.valid[i] & ~np.isnan(panel.y[i])
            return np.nan_to_num(panel.y[i]).astype(np.float32), mask

        @tf.function(reduce_retracing=True)
        def step(x, y, mask):
            with tf.GradientTape() as tape:
                pred = tf.reshape(net([x, sector], training=True), (1, N))
                loss = self._loss(pred, y[None], mask[None])
            opt.apply_gradients(zip(tape.gradient(loss, net.trainable_variables),
                                    net.trainable_variables))
            return loss

        xv = np.concatenate([self._x(panel, i) for i in fold.val])
        yv, mv = map(np.stack, zip(*[target(i) for i in fold.val]))
        sv = np.tile(panel.sector, len(fold.val))

        def val_loss():
            pred = tf.reshape(net.predict([xv, sv], batch_size=8192, verbose=0), yv.shape)
            return float(self._loss(pred, tf.constant(yv), tf.constant(mv)))

        rng = np.random.default_rng(seed)
        best, best_w, waited, epoch = np.inf, net.get_weights(), 0, 0
        for epoch in range(1, spec.MAX_EPOCHS + 1):
            for i in rng.permutation(fold.train):
                y, mask = target(i)
                if mask.sum() >= spec.MIN_STOCKS:
                    step(tf.constant(self._x(panel, i)), tf.constant(y), tf.constant(mask))
            loss = val_loss()
            if loss < best - 1e-6:
                best, best_w, waited = loss, net.get_weights(), 0
            else:
                waited += 1
                if waited >= spec.PATIENCE:
                    break
        net.set_weights(best_w)
        return net, {'epochs': epoch, 'best_epoch': epoch - waited,
                     'stopped_early': epoch < spec.MAX_EPOCHS, 'best_val_loss': best}

    def fit(self, panel, fold):
        t0 = time.time()
        self.nets, runs = [], []
        for seed in spec.SEEDS:
            net, info = self._fit_one(panel, fold, seed)
            self.nets.append(net); runs.append(info)
        self.info = {'seeds': runs, 'seconds': round(time.time() - t0, 1)}
        return self

    def predict(self, panel, index):
        N = len(panel.tickers)
        x = np.concatenate([self._x(panel, i) for i in index])
        s = np.tile(panel.sector, len(index))
        runs = [_zscore_rows(_blank_invalid(
                    panel, index, net.predict([x, s], batch_size=8192, verbose=0).reshape(len(index), N)))
                for net in self.nets]
        return np.mean(runs, axis=0)


def make(name):
    if name in spec.NAIVE:
        return Naive(name)
    return {
        'ridge': Ridge,
        'LR': LambdaRank,
        'M-mse': lambda: Neural('mlp', 'mse'),
        'M-list': lambda: Neural('mlp', 'listnet'),
        'L-mse': lambda: Neural('lstm', 'mse'),
        'L-list': lambda: Neural('lstm', 'listnet'),
    }[name]()
