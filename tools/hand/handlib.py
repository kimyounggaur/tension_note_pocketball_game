"""손 그물 도우미: 기준 좌표계와 선형 혼합 스키닝(numpy).
기준 좌표계(왼손, 손바닥을 판에 댄 자세): 손가락 앞쪽 = -Z, 손등 = +Y, 엄지 쪽 = +X, 원점 = 손목 관절. 단위는 미터."""
import numpy as np

class Hand:
    def __init__(self, npz='hand_raw.npz'):
        d = np.load(npz, allow_pickle=False)
        self.names = [str(x) for x in d['names']]; self.idx = {n: i for i, n in enumerate(self.names)}
        self.parents = [str(x) for x in d['parents']]
        used = d['used']; remap = -np.ones(len(d['V']), dtype=np.int64); remap[used] = np.arange(len(used))
        J = {str(k): v for k, v in zip(d['jnames'], d['jpos'])}
        w = J['l-hand']; f = J['l-finger-3-1'] - w; f /= np.linalg.norm(f)
        l0 = J['l-finger-5-1'] - J['l-finger-2-1']
        dn = np.cross(f, l0); dn /= np.linalg.norm(dn); l = np.cross(dn, f)
        self.M = np.array([-l, dn, -f]); self.w0 = w                       # 기준 좌표 = M @ (p - 손목)
        can = lambda p: (np.asarray(p) - w) @ self.M.T
        self.P = can(d['V'][used]); self.used = used
        Q = remap[d['faces']]; self.quads = Q
        self.tris = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]
        self.W = d['dense'][used]; self.W = self.W / np.maximum(self.W.sum(1, keepdims=True), 1e-12)
        self.heads = can(d['heads']); self.tails = can(d['tails'])
        self.J = {k: can(v) for k, v in J.items() if k.startswith('l-finger') or k.startswith('l-hand') or k == 'l-elbow'}
        self.uv_face = d['face_uv']; self.VT = d['VT']
        # 감는 방향: 법선이 바깥을 보게 한다
        n = np.cross(self.P[self.tris[:, 1]] - self.P[self.tris[:, 0]], self.P[self.tris[:, 2]] - self.P[self.tris[:, 0]])
        c = self.P[self.tris].mean(1); vol = np.einsum('ij,ij->i', n, c - self.P.mean(0)).sum()
        if vol < 0: self.tris = self.tris[:, ::-1]; self.quads = self.quads[:, ::-1]
        self.children = {n: [m for m in self.names if self.parents[self.idx[m]] == n] for n in self.names}

    # ---- 자세: {뼈: 3x3 회전}. 부모 뼈의 좌표계에서 뼈 머리를 중심으로 돌린다
    def skin(self, local, root_R=None, root_t=None):
        N = len(self.names); G = [None] * N                                 # 뼈마다의 변환: p -> R p + t
        order = []
        def visit(n):
            order.append(n)
            for c in self.children[n]: visit(c)
        roots = [n for n in self.names if self.parents[self.idx[n]] not in self.idx]
        for r in roots: visit(r)
        I = np.eye(3)
        for n in order:
            i = self.idx[n]; p = self.parents[i]
            Rp, tp = G[self.idx[p]] if p in self.idx else (I, np.zeros(3))
            Rl = local.get(n, I); h = self.heads[i]
            # 뼈 머리를 중심으로 돈다: x -> Rp (Rl (x - h) + h) + tp
            G[i] = (Rp @ Rl, Rp @ (h - Rl @ h) + tp)
        out = np.zeros_like(self.P)
        for i in range(N):
            wgt = self.W[:, i]; m = wgt > 0
            if m.any(): out[m] += wgt[m, None] * (self.P[m] @ G[i][0].T + G[i][1])
        self.G = G
        if root_R is not None: out = out @ root_R.T
        if root_t is not None: out = out + root_t
        return out

    def joint_world(self, name, G=None, which='head'):
        G = G or self.G; i = self.idx[name]; p = self.heads[i] if which == 'head' else self.tails[i]
        return G[i][0] @ p + G[i][1]

def rot(axis, deg):
    a = np.asarray(axis, dtype=np.float64); a = a / np.linalg.norm(a); t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
