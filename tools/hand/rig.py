"""MakeHuman 손에 얹은 우리 뼈대: 손가락 첫 관절(너클)을 손가락 사이 갈퀴 자리에서 진짜 너클 자리로 옮기고 둘레의 무게를 다시 칠한다.
그래야 손을 쥘 때 너클에서 접힌다. 손목, 엄지, 손가락 바깥 관절은 원래 무게를 쓴다. 뼈 22개, 이름은 게임용으로 바꾼다."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from hand_src import HandSrc, smooth_normals

MCP = {2: (21.7, -6.7, -89.8), 3: (0.6, -3.1, -89.2), 4: (-19.1, -3.6, -83.5), 5: (-33.7, -7.0, -76.8)}       # mm, 기준 좌표계
CMC = (17.5, -7.0, -26.0)                                                                                       # 엄지 뿌리
NAME = {'lowerarm01.L': 'elbow', 'lowerarm02.L': 'forearm', 'wrist.L': 'wrist', 'metacarpal1.L': 'palm2', 'metacarpal2.L': 'palm3', 'metacarpal3.L': 'palm4', 'metacarpal4.L': 'palm5'}
FN = {1: 'thumb', 2: 'index', 3: 'middle', 4: 'ring', 5: 'little'}
for k in range(1, 6):
    for j in (1, 2, 3): NAME[f'finger{k}-{j}.L'] = f'{FN[k]}{j}'

def sm(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def rig():
    s = HandSrc(); h = s.h; ix = h.idx; P = h.P * 1000; N = smooth_normals(h.P, h.tris); W = h.W.copy()
    for k, p in MCP.items(): h.heads[ix[f'finger{k}-1.L']] = np.array(p) / 1000; h.tails[ix[f'metacarpal{k - 1}.L']] = np.array(p) / 1000
    h.heads[ix['finger1-1.L']] = np.array(CMC) / 1000
    fcol = {k: [ix[f'finger{k}-{j}.L'] for j in (1, 2, 3)] for k in range(1, 6)}; Fold = sum(W[:, fcol[k]].sum(1) for k in (2, 3, 4, 5)); Th = W[:, fcol[1]].sum(1)
    rest = [i for i in range(W.shape[1]) if all(i not in fcol[k] for k in (2, 3, 4, 5))]
    # 네 손가락 줄기를 따라, 그리고 줄기 사이에서의 자리
    ks = (2, 3, 4, 5); S = []; Lx = []
    for k in ks:
        a = np.array(MCP[k]); d = h.J[f'l-finger-{k}-2'] * 1000 - a; d /= np.linalg.norm(d); q = P - a; t = q @ d; S.append(t); Lx.append(a[0] + d[0] / d[2] * (P[:, 2] - a[2]))         # 이 z에서 줄기의 x
    S = np.array(S).T; Lx = np.array(Lx).T; x = P[:, 0]
    share = np.zeros((len(P), 4)); share[x >= Lx[:, 0], 0] = 1; share[x <= Lx[:, 3], 3] = 1
    for i in range(3):
        m = (x < Lx[:, i]) & (x > Lx[:, i + 1]); u = (Lx[m, i] - x[m]) / (Lx[m, i] - Lx[m, i + 1]); u = sm((u - 0.18) / 0.64); share[m, i] = 1 - u; share[m, i + 1] = u
    dors = sm((N[:, 1] + 0.25) / 0.7); s0 = 15.0 + (1.5 - 15.0) * dors; hw = 11.0 + (9.5 - 11.0) * dors
    f = (share * sm((S - (s0 - hw)[:, None]) / (2 * hw)[:, None])).sum(1)
    out = np.where(x > Lx[:, 0], x - Lx[:, 0], np.where(x < Lx[:, 3], Lx[:, 3] - x, 0)); f *= 1 - sm((out - 11) / 9)                                                                  # 엄지 갈퀴와 바깥 날에는 번지지 않게
    f *= 1 - np.clip(Th * 1.4, 0, 1); hand = P[:, 2] < -45; f = np.where(hand, f, 0)
    Fnew = np.maximum(Fold, f); old = np.stack([W[:, fcol[k]].sum(1) for k in ks], 1); od = old / np.maximum(Fold, 1e-9)[:, None]; mix = sm(Fold / 0.5)[:, None]; dist = od * mix + share * (1 - mix)
    W2 = np.zeros_like(W); r = W[:, rest]; W2[:, rest] = r * ((1 - Fnew) / np.maximum(r.sum(1), 1e-9))[:, None]; bad = r.sum(1) < 1e-9
    for a, k in enumerate(ks):
        c = fcol[k]; inner = W[:, c]; tot = inner.sum(1); pr = np.where(tot[:, None] > 0.02, inner / np.maximum(tot, 1e-9)[:, None], np.array([1.0, 0, 0])); W2[:, c] = pr * (Fnew * dist[:, a])[:, None]
    # 다시 칠한 자리만 살짝 고르게 편다
    ed = np.unique(np.sort(np.r_[h.quads[:, [0, 1]], h.quads[:, [1, 2]], h.quads[:, [2, 3]], h.quads[:, [3, 0]]], axis=1), axis=0)
    ch = (np.abs(W2 - W).sum(1) > 0.02).astype(float)
    for _ in range(3):
        A = np.zeros_like(W2); c = np.zeros(len(W2)); np.add.at(A, ed[:, 0], W2[ed[:, 1]]); np.add.at(A, ed[:, 1], W2[ed[:, 0]]); np.add.at(c, ed[:, 0], 1); np.add.at(c, ed[:, 1], 1); A /= c[:, None]
        W2 = W2 + (0.5 * ch)[:, None] * (A - W2)
    W2 = np.maximum(W2, 0); o = np.argsort(-W2, axis=1); np.put_along_axis(W2, o[:, 4:], 0.0, axis=1); W2[W2 < 0.004] = 0; W2 /= W2.sum(1, keepdims=True)
    h.W = W2; s.W4 = W2; j = np.argsort(-W2, axis=1)[:, :4]; s.joints = j[s.vi]; s.weights = np.take_along_axis(W2, j, axis=1)[s.vi]; s.joints = np.where(s.weights > 0, s.joints, 0)
    s.bones = [NAME[n] for n in h.names]; s.changed = int(ch.sum()); return s
