"""손 에셋의 바탕 자료: hand_cut.py가 잘라 낸 왼손과 팔뚝(hand_raw.npz)을 UV 솔기에서 나누고, 정사각 그림판에 다시 놓고,
꼭짓점마다 뼈 무게를 넷으로 줄이고(three.js r128과 glTF의 한도), 매끈한 법선을 만든다.
자료 폴더: 환경 변수 HAND_BUILD(없으면 이 폴더의 build/)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from handlib import Hand

ATLAS = 1024                                   # 그림판의 크기(픽셀). UV는 0~1로 적으니 그림은 어느 크기로 내도 된다
SRC = 2048                                     # UV가 가리키는 MakeHuman 피부 그림의 크기

BUILD = os.environ.get('HAND_BUILD') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build')

def smooth_normals(P, tris):
    n = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]); N = np.zeros_like(P)
    for k in range(3):                         # 모서리 각도로 무게를 준다
        a, b, c = P[tris[:, k]], P[tris[:, (k + 1) % 3]], P[tris[:, (k + 2) % 3]]
        u, v = b - a, c - a; cosv = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-18)
        w = np.arccos(np.clip(cosv, -1, 1)) / np.maximum(np.linalg.norm(n, axis=1), 1e-18)
        np.add.at(N, tris[:, k], n * w[:, None])
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-18)

def islands(uvf):
    par = {}
    def find(a):
        while par.setdefault(a, a) != a: par[a] = par[par[a]]; a = par[a]
        return a
    for f in uvf:
        r = find(int(f[0]))
        for t in f[1:]: par[find(int(t))] = r
    lab = np.array([find(int(f[0])) for f in uvf]); u, inv = np.unique(lab, return_inverse=True)
    order = np.argsort(-np.bincount(inv)); rank = np.empty_like(order); rank[order] = np.arange(len(order))
    return rank[inv]

def pack(VT, uvf, isl, pad=8):
    """손 조각은 그림판을 채우게 키우고, 팔뚝 조각은 90도 돌려 왼쪽 위 빈 곳에 놓는다. 돌려주는 값: 그림판 UV(x 오른쪽, y 아래, 0~1)와 배율"""
    px = np.c_[VT[:, 0] * SRC, (1 - VT[:, 1]) * SRC]; out = np.full((len(VT), 2), np.nan)
    a = np.unique(uvf[isl == 0]); b = np.unique(uvf[isl == 1])
    mn, mx = px[a].min(0), px[a].max(0); s = (ATLAS - 2 * pad) / (mx - mn).max()
    out[a] = (px[a] - mn) * s + pad
    q = np.c_[px[b][:, 1], -px[b][:, 0]]; mn2, mx2 = q.min(0), q.max(0)
    s2 = FORE_SCALE * s
    out[b] = (q - mn2) * s2 + np.array(FORE_AT)
    return out / ATLAS, s, s2, px
FORE_SCALE, FORE_AT = 0.78, (8, 8)

class HandSrc:
    def __init__(self, here=None):
        here = here or BUILD
        h = self.h = Hand(os.path.join(here, 'hand_raw.npz')); self.names = h.names
        raw = np.load(os.path.join(here, 'hand_raw.npz')); q0 = raw['faces']; remap = -np.ones(len(raw['V']), np.int64); remap[raw['used']] = np.arange(len(raw['used']))
        # 면을 뒤집었으면 UV 모서리도 같이 뒤집는다
        rev = not np.array_equal(remap[q0][0], h.quads[0]); uvf = h.uv_face[:, ::-1] if rev else h.uv_face
        assert np.array_equal((remap[q0][:, ::-1] if rev else remap[q0]), h.quads)
        self.isl = islands(uvf); auv, self.s_hand, self.s_fore, self.src_px = pack(h.VT, uvf, self.isl)
        pairs, inv = np.unique(np.c_[h.quads.reshape(-1), uvf.reshape(-1)], axis=0, return_inverse=True); inv = inv.reshape(-1, 4)
        self.vi, self.ti = pairs[:, 0], pairs[:, 1]                      # 나눈 꼭짓점 → 매끈한 꼭짓점 / UV 번호
        self.quads = inv; self.tris = np.r_[inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]]; self.tri_face = np.r_[np.arange(len(inv)), np.arange(len(inv))]
        self.P = h.P[self.vi]; self.N = smooth_normals(h.P, h.tris)[self.vi]
        self.uv = auv[self.ti]; self.uv_src = self.src_px[self.ti]       # 그림판(0~1, y 아래), 원본 피부 그림의 픽셀
        W = h.W.copy(); o = np.argsort(-W, axis=1); np.put_along_axis(W, o[:, 4:], 0.0, axis=1); W /= W.sum(1, keepdims=True)
        self.W4 = W; j = np.argsort(-W, axis=1)[:, :4]
        self.joints = j[self.vi]; self.weights = np.take_along_axis(W, j, axis=1)[self.vi]; self.joints = np.where(self.weights > 0, self.joints, 0)
