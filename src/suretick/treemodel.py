"""Run a saved LightGBM model without LightGBM.

LightGBM's compiled library needs the OpenMP runtime, which a Mac does not have until `brew install
libomp`. The live models we ship are LightGBM's plain-text format, so this reads that text and evaluates the
trees with numpy: the same probabilities as ``Booster.predict`` (checked against the real thing in the tests),
a little slower (about 0.2 ms for one row). Only prediction is supported, which is all a shipped model needs.
"""

from __future__ import annotations

import numpy as np

ZERO = 1e-35  # LightGBM's "is zero" threshold for features it treats as missing when zero


class TextBooster:
    """``predict(X)`` and ``predict_row(x)`` for a model given as LightGBM's text (``model_to_string()``)."""

    def __init__(self, model_str: str):
        header, trees = self._split(model_str)
        self.n_class = int(header.get("num_class", "1"))
        self.per_iter = int(header.get("num_tree_per_iteration", str(self.n_class)))
        objective = header.get("objective", "").split()
        self.kind = objective[0] if objective else "regression"
        if self.kind not in ("multiclass", "binary"):
            raise ValueError(f"unsupported objective: {self.kind}")
        self.sigmoid = 1.0
        for part in objective[1:]:
            if part.startswith("sigmoid:"):
                self.sigmoid = float(part.split(":")[1])
        self.n_features = int(header["max_feature_idx"]) + 1
        self._build(trees)

    @staticmethod
    def _split(text: str):
        header: dict[str, str] = {}
        trees: list[dict[str, str]] = []
        current = None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("end of trees"):
                break
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key == "Tree":
                current = {}
                trees.append(current)
            elif current is None:
                header[key] = value
            else:
                current[key] = value
        return header, trees

    @staticmethod
    def _numbers(tree: dict, key: str, dtype=float) -> np.ndarray:
        return np.array(tree.get(key, "").split(), dtype=dtype)

    def _build(self, trees: list[dict]) -> None:
        feat, thr, left, right, miss, dleft, value = [], [], [], [], [], [], []
        roots, depth = [], 0
        for tree in trees:
            if int(tree.get("num_cat", "0")) > 0:
                raise ValueError("categorical splits are not supported")
            n_leaves = int(tree["num_leaves"])
            leaves = self._numbers(tree, "leaf_value")
            internal = n_leaves - 1
            base = len(feat)
            roots.append(base)
            # Internal nodes come first (ids base..base+internal-1), then the leaves (as nodes that point to
            # themselves, so a walk that has reached a leaf stays there until every tree has finished).
            sf = self._numbers(tree, "split_feature", int)
            th = self._numbers(tree, "threshold")
            dt = self._numbers(tree, "decision_type", int)
            lc = self._numbers(tree, "left_child", int)
            rc = self._numbers(tree, "right_child", int)

            def target(c, base=base, internal=internal):
                return base + c if c >= 0 else base + internal + (~c)

            for i in range(internal):
                feat.append(sf[i])
                thr.append(th[i])
                left.append(target(lc[i]))
                right.append(target(rc[i]))
                miss.append((dt[i] >> 2) & 3)
                dleft.append(bool(dt[i] & 2))
                value.append(0.0)
            for j in range(n_leaves):
                me = base + internal + j
                feat.append(0)
                thr.append(np.inf)
                left.append(me)
                right.append(me)
                miss.append(0)
                dleft.append(True)
                value.append(leaves[j])
            if n_leaves == 1:  # a tree that is a single leaf: start on it
                roots[-1] = base + internal
            depth = max(depth, self._depth(lc, rc, internal))
        self.root = np.array(roots, dtype=np.int64)
        self.feat = np.array(feat, dtype=np.int64)
        self.thr = np.array(thr, dtype=np.float64)
        self.left = np.array(left, dtype=np.int64)
        self.right = np.array(right, dtype=np.int64)
        self.miss = np.array(miss, dtype=np.int64)
        self.dleft = np.array(dleft, dtype=bool)
        self.value = np.array(value, dtype=np.float64)
        self.depth = depth
        self.class_of_tree = np.arange(len(roots)) % self.per_iter

    @staticmethod
    def _depth(lc: np.ndarray, rc: np.ndarray, internal: int) -> int:
        if internal == 0:
            return 0
        deepest, stack = 0, [(0, 1)]
        while stack:
            node, d = stack.pop()
            deepest = max(deepest, d)
            for child in (lc[node], rc[node]):
                if child >= 0:
                    stack.append((child, d + 1))
        return deepest

    def num_feature(self) -> int:
        return self.n_features

    def _raw(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        rows = np.arange(n)[:, None]
        node = np.broadcast_to(self.root, (n, len(self.root))).copy()
        for _ in range(self.depth):
            x = X[rows, self.feat[node]]
            nan, mt = np.isnan(x), self.miss[node]
            x = np.where(nan & (mt != 2), 0.0, x)  # "no missing values in training": NaN is read as 0
            missing = ((mt == 2) & nan) | ((mt == 1) & (np.abs(x) <= ZERO))
            go_left = np.where(missing, self.dleft[node], x <= self.thr[node])
            node = np.where(go_left, self.left[node], self.right[node])
        leaf = self.value[node]  # (rows, trees)
        raw = np.zeros((n, self.per_iter))
        for k in range(self.per_iter):
            raw[:, k] = leaf[:, self.class_of_tree == k].sum(axis=1)
        return raw

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probabilities like ``Booster.predict``: (rows, classes), or (rows,) for a two-class model."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] < self.n_features:
            raise ValueError(f"expected {self.n_features} features per row")
        out = []
        for start in range(0, len(X), 2000):  # keeps the (rows x trees) work arrays small
            raw = self._raw(X[start : start + 2000])
            if self.kind == "binary":
                out.append(1.0 / (1.0 + np.exp(-self.sigmoid * raw[:, 0])))
            else:
                e = np.exp(raw - raw.max(axis=1, keepdims=True))
                out.append(e / e.sum(axis=1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, self.per_iter))

    def predict_row(self, x: np.ndarray) -> np.ndarray:
        """One row's probabilities as a flat array (one value for a two-class model)."""
        p = self.predict(np.asarray(x, dtype=np.float64)[None])
        return p.reshape(-1)
