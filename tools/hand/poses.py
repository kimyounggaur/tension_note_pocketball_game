"""두 손의 자세를 닿는 자리에서 푼다: 손끝 살과 손바닥 뒤축은 판에 놓이고, 큐는 엄지와 검지 너클 사이 홈에 얹히고, 쥔 손가락은 피부가 큐에 닿을 때까지 감긴다.
자세는 모두 왼손 그물의 기준 좌표계로 적는다. 오른손은 거울상이다.
기준점(미터): 받치기 = 홈에서 큐 바로 아래 판의 점, 치는 쪽 -Z, 위 +Y.  쥐기 = 주먹 안 큐 축의 점, 큐 끝 쪽 -Z, 위 +Y."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from handlib import rot
from rig import rig, FN

X, Y, Z = np.eye(3)
BALL = 0.05715

def minrot(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); c = float(a @ b); ax = np.cross(a, b); s = np.linalg.norm(ax)
    return np.eye(3) if s < 1e-9 else rot(ax / s, np.degrees(np.arctan2(s, c)))

def tdir(down, yaw):
    """판 좌표계의 방향: 수평에서 down도 아래로, 새끼손가락 쪽(왼쪽)으로 yaw도"""
    p, y = np.radians(down), np.radians(yaw); g = 0.62 * y * np.sin(p) ** 2                                         # 손가락이 설수록 벌림이 옆으로 펼친 부채꼴이 된다
    d = np.array([-np.sin(y) * np.cos(p) - np.sin(g) * np.sin(p), -np.cos(g) * np.sin(p), -np.cos(y) * np.cos(p)]); return d / np.linalg.norm(d)

class Poser:
    def __init__(self):
        self.s = rig(); self.h = h = self.s.h; ix = h.idx; W = h.W; self.bone = [f'finger{k}-{j}.L' for k in range(1, 6) for j in (1, 2, 3)]
        self.order = []
        def visit(n):
            self.order.append(n)
            for c in h.children[n]: visit(c)
        visit('lowerarm01.L')
        self.tip = {k: np.where(W[:, ix[f'finger{k}-3.L']] > 0.5)[0] for k in range(1, 6)}
        self.seg = {(k, j): np.where(W[:, ix[f'finger{k}-{j}.L']] > 0.6)[0] for k in range(1, 6) for j in (1, 2, 3)}
        hb = [i for i, n in enumerate(h.names) if not n.startswith('lowerarm')]; self.handw = W[:, hb].sum(1)
        thumb = W[:, [ix[f'finger1-{j}.L'] for j in (1, 2, 3)]].sum(1); fing = sum(W[:, ix[f'finger{k}-{j}.L']] for k in (2, 3, 4, 5) for j in (1, 2, 3))
        self.heel = np.where((self.handw > 0.6) & (h.P[:, 2] > -0.058) & (h.P[:, 2] < 0.004) & (h.P[:, 1] < 0.0) & (fing < 0.2))[0]
        self.hand_v = np.where(self.handw > 0.6)[0]; self.fore_v = np.where(self.handw < 0.4)[0]
        self.bd = {n: h.tails[ix[n]] - h.heads[ix[n]] for n in h.names}

    # ---- 손 좌표계의 순운동학(손목 관절 = 원점, 손목 회전 = 없음)
    def fk(self, loc, root=None):
        h = self.h; G = {}; I = np.eye(3)
        for n in self.order:
            i = h.idx[n]; p = h.parents[i]; Rl = loc.get(n, I); hd = h.heads[i]
            if n in ('lowerarm01.L', 'lowerarm02.L') and root is None: G[n] = (I, np.zeros(3)); continue
            Rp, tp = G[p] if p in G else (root if root is not None else (I, np.zeros(3)))
            G[n] = (Rp @ Rl, Rp @ (hd - Rl @ hd) + tp)
        return G
    def pts(self, G, idx):
        h = self.h; out = np.zeros((len(idx), 3)); W = h.W[idx]; P = h.P[idx]
        for n, (R, t) in G.items():
            w = W[:, h.idx[n]]; m = w > 0
            if m.any(): out[m] += w[m, None] * (P[m] @ R.T + t)
        return out
    def chain(self, loc, bones, dirs, twists=(0, 0, 0)):
        """한 손가락의 뼈들이 dirs(손 좌표계)를 향하게 하는 회전. 부모 = 지금 손바닥뼈의 회전"""
        h = self.h; p = h.parents[h.idx[bones[0]]]; Rp = np.eye(3); par = []
        while p in h.idx and p not in ('lowerarm02.L', 'lowerarm01.L', 'wrist.L'): par.append(p); p = h.parents[h.idx[p]]
        for q in reversed(par): Rp = Rp @ loc.get(q, np.eye(3))
        for b, d, tw in zip(bones, dirs, twists):
            d0 = self.bd[b]; Rw = minrot(Rp @ d0, np.asarray(d, float)) @ Rp
            if tw: Rw = Rw @ rot(d0, tw)
            loc[b] = Rp.T @ Rw; Rp = Rw

    # ---- 받치는 손 ------------------------------------------------------------------------------------------------------------------------------
    def bridge(self, q):
        """q: palm(손등을 세우는 각도), lift(뒤축을 더 드는 높이, m), pip/dip(손가락 굽힘), yaw(벌림), 엄지 방향, 손과 팔뚝의 각도, 홈 높이를 재는 큐 기울기"""
        loc = {}; Rp = rot(Y, q['hand_yaw']) @ rot(X, q['palm']) @ rot(Z, q.get('roll', 0)); toH = Rp.T; Rf = rot(Y, q['fore_yaw']) @ rot(X, -q['fore_pitch']); loc['wrist.L'] = Rf.T @ Rp
        for n, a in q.get('cup', {}).items(): loc[n] = rot(X, a)                                                      # 손바닥뼈: 너클 줄이 살짝 둥글게
        hl = lambda: {n: v for n, v in loc.items() if n != 'wrist.L'}                                                   # 손에서 본 같은 자세(손목 회전 없음)
        self.chain(loc, [f'finger1-{j}.L' for j in (1, 2, 3)], [np.array(v, float) for v in q['thumb']], q.get('thumb_tw', (0, 0, 0)))
        g = self.fk(loc, root=(Rf, np.zeros(3))); low_all = np.r_[self.heel, self.fore_v, np.where((self.handw >= 0.4) & (self.h.P[:, 2] > -0.03))[0]]
        y0 = -self.pts(g, low_all)[:, 1].min() + q['lift'] - 0.0006                                                     # 손목 관절의 높이: 뒤축, 손목, 팔뚝이 판 위에 있게
        for k in (2, 3, 4, 5):
            bones = [f'finger{k}-{j}.L' for j in (1, 2, 3)]; pip, dip = q['pip'][k - 2], q['dip'][k - 2]; yw = q['yaw'][k - 2]
            def low(a):
                self.chain(loc, bones, [toH @ rot(Y, q['hand_yaw']) @ tdir(a + e, yw) for e in (0, pip, pip + dip)]); g = self.fk(hl())
                return (self.pts(g, np.r_[self.tip[k], self.seg[(k, 2)]]) @ Rp.T)[:, 1].min() + y0
            lo, hi = -25.0, 88.0                                                                                           # 더 숙이면 손끝이 내려간다
            for _ in range(22):
                mid = (lo + hi) / 2
                if low(mid) > -0.0008: lo = mid
                else: hi = mid
            low(lo)
        g = self.fk(loc, root=(Rf, np.array([0, y0, 0])))
        P = self.pts(g, np.arange(len(self.h.P)))
        # 홈: 큐를 옆으로 옮겨 보며 가장 낮게 놓이는 자리를 고른다
        xs = self.pts(g, self.seg[(2, 1)])[:, 0].mean(); r = 0.0071; kn = g['finger2-1.L'][0] @ self.h.heads[self.h.idx['finger2-1.L']] + g['finger2-1.L'][1]
        z0 = kn[2] + q.get('groove_z', 0.004); best = None; t = np.tan(np.radians(q['tilt'])); H = P[self.hand_v]
        for dx in np.arange(kn[0] - 0.004, kn[0] + 0.034, 0.0005):
            d = np.abs(H[:, 0] - dx); m = (d < r) & (np.abs(H[:, 2] - z0) < 0.10); need = (H[m, 1] + np.sqrt(r * r - d[m] ** 2) - (H[m, 2] - z0) * t).max() if m.any() else 0
            if best is None or need < best[0]: best = (need, dx)
        rest, x0 = best
        sh = np.array([-x0, 0, -z0]); root = (Rf, np.array([0, y0, 0]) + sh)
        return dict(loc=loc, root=root, rest=float(rest), P=P + sh, G=self.fk(loc, root=root), y0=y0)

    # ---- 쥔 손(왼손으로 적는다. 거울상이 오른손이다) ---------------------------------------------------------------------
    def axis_dist(self, idx, g, c, e):
        p = self.pts(g, idx) - c; return np.linalg.norm(np.cross(p, e), axis=1).min()
    def hook(self, q):
        """큐가 놓이는 자리: 검지와 중지를 적힌 대로 굽히고, 첫째·둘째 마디에 함께 닿는 축(x = 0에서의 y, z와 기울기)을 찾는다"""
        loc = {}; r = q['r']
        for n, a in q.get('cup', {}).items(): loc[n] = rot(X, a)
        for k in (2, 3):
            f = q['flex'][k - 2]; yw = q['yaw'][k - 2]; self.chain(loc, [f'finger{k}-{j}.L' for j in (1, 2, 3)], [tdir(a, yw) for a in (f[0], f[0] + f[1], sum(f))])
        g = self.fk(loc); segs = [self.pts(g, self.seg[(k, j)]) for k in (2, 3) for j in (1, 2)]; w = (0.6, 1.0, 1.0, 1.4)
        def cost(v):
            c = np.array([0, v[0], v[1]]); e = np.array([np.cos(v[2]), 0, -np.sin(v[2])]); return sum(wi * (np.linalg.norm(np.cross(p - c, e), axis=1).min() - (r - 0.0008)) ** 2 for p, wi in zip(segs, w)) * 1e6 + q.get('slant_w', 0.06) * np.degrees(v[2] - np.radians(q['slant'])) ** 2
        v = np.array([-0.038, -0.093, np.radians(q['slant'])]); st = np.array([0.006, 0.006, np.radians(5)]); best = cost(v)
        for _ in range(160):
            imp = False
            for i in range(3):
                for sg in (1, -1):
                    t = v.copy(); t[i] += sg * st[i]; c = cost(t)
                    if c < best: best, v, imp = c, t, True
            if not imp: st *= 0.6
        return np.array([0, v[0], v[1]]), np.array([np.cos(v[2]), 0, -np.sin(v[2])]), best
    def grip(self, q, axis=None):
        """손가락이 큐(반지름 r)에 감긴다. open: 손가락마다 0 = 감김, 1 = 풂. 돌려주는 값: 회전들과 손 좌표계의 큐 축(점, 끝 쪽 방향)"""
        loc = {}; r = q['r']; c, e, err = axis or self.hook(q); sol = {}
        for n, a in q.get('cup', {}).items(): loc[n] = rot(X, a)
        dist = lambda idx, g: self.axis_dist(idx, g, c, e)
        for k in (2, 3, 4, 5):
            bones = [f'finger{k}-{j}.L' for j in (1, 2, 3)]; f0, f1, f2 = q['flex'][k - 2]; yw = q['yaw'][k - 2]; op = q['open'][k - 2]
            def run(a, b_, c_): self.chain(loc, bones, [tdir(a, yw), tdir(a + b_, yw), tdir(a + b_ + c_, yw)]); return self.fk(loc)
            def solve(fn, lo, hi, idx):
                """lo에서 시작해 피부가 닿을 때까지 굽힌다. hi를 넘지 않는다"""
                last = lo
                for v in np.linspace(lo, hi, 60):
                    if dist(idx, fn(v)) < r - 0.0008: break
                    last = v
                return last
            a = solve(lambda v: run(v, 0, 0), 5, f0, self.seg[(k, 1)])
            for _ in range(24):                                                                                             # 짧은 손가락은 가운데 마디가 충분히 굽을 때까지 너클을 편다
                b_ = solve(lambda v: run(a, v, 0), 10, f1 + 25, self.seg[(k, 2)])
                if b_ >= q.get('min_pip', 0.62) * f1 or a <= 8: break
                a -= 2.0
            c_ = solve(lambda v: run(a, b_, v), 5, f2 + 15, self.seg[(k, 3)])
            a -= op * q.get('op0', 8); b_ -= op * q.get('op1', 26); c_ -= op * q.get('op2', 10); run(a, max(b_, 8), max(c_, 5)); sol[k] = (round(a, 1), round(b_, 1), round(c_, 1))
        t = [np.array(v, float) for v in q['thumb']]
        def runt(v):
            R = rot(X, v); self.chain(loc, [f'finger1-{j}.L' for j in (1, 2, 3)], [t[0], R @ t[1], R @ t[2]], q.get('thumb_tw', (0, 0, 0))); return self.fk(loc)
        lo, hi = q.get('thumb_range', (-30, 40)); idx = np.r_[self.seg[(1, 3)], self.seg[(1, 2)]]; last = lo
        for v in np.linspace(lo, hi, 80):
            if dist(idx, runt(v)) < r - 0.0006: break
            last = v
        runt(last); return dict(loc=loc, c=c, e=e, err=err, sol=sol, thumb=round(float(last), 1))

BRIDGE = dict(hand_yaw=2.0, fore_yaw=-24.0, fore_pitch=8.0, palm=8.0, lift=0.0, pip=(7, 9, 8, 10), dip=(5, 6, 5, 6), yaw=(-3, 9, 21, 37), roll=3.0, tilt=8.0,
              cup={'metacarpal3.L': -2.0, 'metacarpal4.L': -5.0},
              thumb=[(0.78, 0.02, -0.62), (0.18, 0.40, -0.90), (0.20, 0.62, -0.76)], thumb_tw=(0, 0, 0))
def mix(a, b, u):
    if isinstance(a, dict): return {k: mix(a.get(k, 0), b.get(k, 0), u) for k in a}
    if isinstance(a, (tuple, list)): return [mix(x, y, u) for x, y in zip(a, b)]
    return a + (b - a) * u
MID = dict(BRIDGE, palm=30.0, pip=(16, 19, 18, 22), dip=(10, 12, 11, 12), yaw=(-4, 9, 22, 39), fore_pitch=9.0, tilt=14.0, thumb=[(0.80, 0.02, -0.60), (0.22, 0.42, -0.88), (0.24, 0.66, -0.71)])
HIGH = dict(BRIDGE, palm=27.0, lift=0.0375, pip=(22, 26, 26, 30), dip=(10, 12, 11, 12), yaw=(-13, 8, 29, 52), fore_pitch=16.0, tilt=32.0, thumb=[(0.80, 0.10, -0.58), (0.30, 0.52, -0.80), (0.30, 0.74, -0.60)])
def bridge_q(u):
    """u 0~1 = 납작한 손 → 둥글게 세운 손, 1~2 = 둥글게 세운 손 → 손끝으로 선 손"""
    return mix(BRIDGE, MID, u) if u <= 1 else mix(MID, HIGH, u - 1)

GRIP = dict(slant=14.0, r=0.0108, flex=[(38, 74, 34), (46, 82, 36), (52, 80, 38), (54, 72, 36)], yaw=(-3, 1, 5, 10), open=(0, 0, 0, 0), cup={'metacarpal3.L': 4.0, 'metacarpal4.L': 9.0},
            thumb=[(0.62, -0.62, -0.48), (0.10, -0.72, -0.69), (-0.22, -0.72, -0.66)], thumb_range=(-25, 45))
