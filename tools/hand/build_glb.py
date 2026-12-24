"""3단계. hand_L.glb와 hand_R.glb를 쓴다: 뼈에 묶인 그물 하나, 뼈 22개, 계단식 클립 "Poses"(k번 자세를 k초 동안 지킨다), extras에 자세 표.
Draco와 KTX2는 쓰지 않는다. 그림은 옆에 놓인 PNG 파일을 가리킨다.
쓰는 법: HAND_BUILD=BUILD_DIR python3 -I build_glb.py OUT_DIR [점검용 꼭짓점 REF.npz]"""
import json, os, struct, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from poses import Poser, bridge_q, BRIDGE, MID, HIGH, GRIP, BALL, mix, rot, X, Y, Z
from rig import NAME

def quat(R):
    """회전 행렬 → 단위 사원수 x, y, z, w(w >= 0)"""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], R[1, 0] + R[0, 1], R[2, 0] + R[0, 2], R[2, 1] - R[1, 2]], [0, R[1, 1] - R[0, 0] - R[2, 2], R[2, 1] + R[1, 2], R[0, 2] - R[2, 0]],
                  [0, 0, R[2, 2] - R[0, 0] - R[1, 1], R[1, 0] - R[0, 1]], [0, 0, 0, R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    w, v = np.linalg.eigh(K + np.triu(K, 1).T); q = v[:, -1]; q = q if q[3] >= 0 else -q; return q / np.linalg.norm(q)

def proxies(po, G):
    """손을 놓을 자리를 찾을 때 손을 대신하는 구 22개: [x, y, z, r], 공 지름 단위, 기준점 좌표. 차례: 손끝 5, 끝 마디 5, 가운데 마디 5, 너클 4, 손바닥, 뒤축, 손목"""
    h = po.h; hd = lambda n: G[n][0] @ h.heads[h.idx[n]] + G[n][1]; tl = lambda n: G[n][0] @ h.tails[h.idx[n]] + G[n][1]; f = lambda k, j: f'finger{k}-{j}.L'
    pts = [(tl(f(k, 3)) * 0.72 + hd(f(k, 3)) * 0.28, 0.13) for k in range(1, 6)] + [(hd(f(k, 3)), 0.14) for k in range(1, 6)] + [(hd(f(k, 2)), 0.17) for k in range(1, 6)] + [(hd(f(k, 1)), 0.21) for k in (2, 3, 4, 5)]
    kn = np.mean([hd(f(k, 1)) for k in (2, 3, 4, 5)], axis=0); w = hd('wrist.L'); pts += [(kn * 0.5 + w * 0.5, 0.30), (kn * 0.22 + w * 0.78, 0.30), (w, 0.32)]
    return [[round(float(v), 3) for v in p / BALL] + [r] for p, r in pts]

def make_poses(po):
    """왼손의 자세 목록: 이름, 갈래, 뼈 회전, 손목 자리, 손 회전, 팔뚝 회전, 덧붙임"""
    out = [dict(name='rest', kind='rest', loc={}, hand=(np.eye(3), np.zeros(3)), fore=np.eye(3), meta={})]
    for i, u in enumerate((0, 0.3, 0.65, 1.0, 1.3, 1.65, 2.0)):
        r = po.bridge(bridge_q(u)); Rf, t = r['root']; Rp = Rf @ r['loc']['wrist.L']
        P = r['P']; hv = P[po.hand_v]
        out.append(dict(name=f'bridge{i}', kind='bridge', loc={k: v for k, v in r['loc'].items() if k != 'wrist.L'}, hand=(Rp, t), fore=Rf,
                        meta=dict(rest=round(r['rest'] / BALL, 4), body=proxies(po, r['G']))))
    r = po.bridge(bridge_q(0.3)); Rf, t = r['root']; loc = {k: v for k, v in r['loc'].items() if k != 'wrist.L'}                       # 자리를 찾는 동안 판에서 살짝 든 손가락
    for k in (2, 3, 4, 5):
        for j, a in zip((1, 2, 3), (15, -11, -6)): loc[f'finger{k}-{j}.L'] = rot(X, a) @ loc[f'finger{k}-{j}.L']
    out.append(dict(name='hover', kind='bridge', loc=loc, hand=(Rf @ r['loc']['wrist.L'], t + np.array([0, 0.05 * BALL, 0])), fore=Rf, meta=dict(rest=round(r['rest'] / BALL + 0.05, 4))))
    ax = None; e = None
    for name, op in (('grip', (0, 0, 0, 0)), ('grip_half', (0.10, 0.35, 0.55, 0.65)), ('grip_open', (0.20, 0.65, 1.0, 1.15))):
        q = dict(GRIP, open=op); g = po.grip(q, axis=ax); ax = ax or (g['c'], g['e'], g['err']); c, e = g['c'], g['e']
        # 쥐기의 기준점: 원점 = 큐 축 위, -Z = 큐 끝 쪽(왼손 그물에서는 +e), +Y = 위.  손 좌표계: -Z = 아래, +X = 큐 끝 쪽, +Y = 바깥
        f = e / np.linalg.norm(e); up = np.array([0, 0, 1.0]); up = up - f * (up @ f); up /= np.linalg.norm(up); side = np.cross(up, -f)       # 손에서 본 기준 축: x = side, y = up, z = -f
        R = np.array([side, up, -f]); t = -R @ c
        out.append(dict(name=name, kind='grip', loc=dict(g['loc']), hand=(R, t), fore=R.copy(), meta=dict(open=[float(v) for v in op])))
    return out

def tangents(P, N, uv, tris):
    """xyz = +U 방향, w = cross(N, T) * w가 그림의 위쪽을 보게 하는 부호(glTF 노멀맵 규칙)"""
    e1, e2 = P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]; d1, d2 = uv[tris[:, 1]] - uv[tris[:, 0]], uv[tris[:, 2]] - uv[tris[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(np.abs(det) > 1e-14, 1 / np.where(np.abs(det) > 1e-14, det, 1), 0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r; b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r; a = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True)
    T = np.zeros_like(P); B = np.zeros_like(P); nt = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-18) * a; nb = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-18) * a
    for k in range(3): np.add.at(T, tris[:, k], nt); np.add.at(B, tris[:, k], nb)
    T -= N * (T * N).sum(1, keepdims=True); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-18); w = np.where((np.cross(N, T) * -B).sum(1) >= 0, 1.0, -1.0); return np.c_[T, w]

def write(po, poses, side, path):
    s = po.s; h = po.h; S = np.diag([-1.0, 1, 1]) if side == 'R' else np.eye(3); mir = side == 'R'
    names = h.names; bones = [NAME[n] for n in names]; parent = [h.idx.get(h.parents[i], -1) for i in range(len(names))]
    heads = h.heads @ S; P = (s.P @ S).astype(np.float32); N = (s.N @ S).astype(np.float32); tris = s.tris[:, ::-1] if mir else s.tris; uv = s.uv.astype(np.float32)
    w = np.floor(s.weights * 255 + 0.5).astype(int); w[:, 0] += 255 - w.sum(1); w = w.astype(np.uint8); jn = np.where(w > 0, s.joints, 0).astype(np.uint8)
    bin_, views, acc = bytearray(), [], []
    def add(a, comp, typ, target=None, mm=False, norm=False):
        while len(bin_) % 4: bin_.append(0)
        b = a.tobytes(); v = {'buffer': 0, 'byteOffset': len(bin_), 'byteLength': len(b)}
        if target: v['target'] = target
        bin_.extend(b); views.append(v); d = {'bufferView': len(views) - 1, 'componentType': comp, 'count': len(a), 'type': typ}
        if mm: d['min'] = [float(x) for x in np.atleast_2d(a.reshape(len(a), -1)).min(0)]; d['max'] = [float(x) for x in np.atleast_2d(a.reshape(len(a), -1)).max(0)]
        if norm: d['normalized'] = True
        acc.append(d); return len(acc) - 1
    F, U8, U16 = 5126, 5121, 5123
    at = {'POSITION': add(P, F, 'VEC3', 34962, mm=True), 'NORMAL': add(N, F, 'VEC3', 34962), 'TANGENT': add(tangents(P.astype(float), N.astype(float), uv.astype(float), tris).astype(np.float32), F, 'VEC4', 34962), 'TEXCOORD_0': add(uv, F, 'VEC2', 34962), 'JOINTS_0': add(jn, U8, 'VEC4', 34962), 'WEIGHTS_0': add(w, U8, 'VEC4', 34962, norm=True)}
    idx = add(tris.astype(np.uint16).reshape(-1), U16, 'SCALAR', 34963)
    ibm = np.tile(np.eye(4), (len(names), 1, 1)); ibm[:, :3, 3] = -heads; ibm_a = add(ibm.transpose(0, 2, 1).astype(np.float32).reshape(-1, 16), F, 'MAT4')
    nodes = [{'name': f'hand_{side}', 'mesh': 0, 'skin': 0}]; base = len(nodes)
    for i, b in enumerate(bones):
        t = heads[i] - (heads[parent[i]] if parent[i] >= 0 else 0); nd = {'name': b, 'translation': [round(float(x), 7) for x in t]}
        ch = [base + j for j in range(len(names)) if parent[j] == i]
        if ch: nd['children'] = ch
        nodes.append(nd)
    # 클립: 뼈마다의 회전. 팔꿈치 뼈는 기준점에서의 자리도 함께 갖는다
    tt = add(np.arange(len(poses), dtype=np.float32), F, 'SCALAR', mm=True); ch, sm = [], []; wi = names.index('wrist.L')
    rots = np.zeros((len(poses), len(names), 4)); trans = np.zeros((len(poses), 3))
    for k, p in enumerate(poses):
        Rp, tw = p['hand']; Rf = p['fore']; loc = dict(p['loc']); loc['wrist.L'] = Rf.T @ Rp; loc['lowerarm01.L'] = Rf
        el = np.asarray(tw) + Rf @ h.heads[0]                                                                    # 손목 관절이 tw에 있을 때 팔꿈치 관절의 자리
        trans[k] = el @ S
        for i, n in enumerate(names): rots[k, i] = quat(S @ loc.get(n, np.eye(3)) @ S)
    for k in range(1, len(poses)):                                                                               # 이웃한 키를 4차원 구의 같은 쪽에 둔다
        f = (rots[k] * rots[k - 1]).sum(1) < 0; rots[k][f] *= -1
    for i in range(len(names)):
        o = add(rots[:, i].astype(np.float32), F, 'VEC4'); sm.append({'input': tt, 'output': o, 'interpolation': 'STEP'}); ch.append({'sampler': len(sm) - 1, 'target': {'node': base + i, 'path': 'rotation'}})
    o = add(trans.astype(np.float32), F, 'VEC3'); sm.append({'input': tt, 'output': o, 'interpolation': 'STEP'}); ch.append({'sampler': len(sm) - 1, 'target': {'node': base, 'path': 'translation'}})
    table = [dict(name=p['name'], kind=p['kind'], t=k, wrist=[round(float(x), 6) for x in np.asarray(p['hand'][1]) @ S], hand=[round(float(x), 6) for x in quat(S @ p['hand'][0] @ S)], **p['meta']) for k, p in enumerate(poses)]
    js = {'asset': {'version': '2.0', 'generator': 'tension-pocketball hand tools', 'copyright': 'mesh, weights and skin photo: MakeHuman / MPFB 2 assets, CC0 1.0'}, 'scene': 0, 'scenes': [{'nodes': [0, base]}], 'nodes': nodes,
          'meshes': [{'name': f'hand_{side}', 'primitives': [{'attributes': at, 'indices': idx, 'material': 0}]}],
          'materials': [{'name': 'skin', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicRoughnessTexture': {'index': 2}, 'metallicFactor': 0.0, 'roughnessFactor': 1.0}, 'normalTexture': {'index': 1, 'scale': 1.0}}],
          'textures': [{'source': i, 'sampler': 0} for i in range(3)], 'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
          'images': [{'uri': 'hand_skin.png', 'name': 'hand_skin'}, {'uri': 'hand_normal.png', 'name': 'hand_normal'}, {'uri': 'hand_rough.png', 'name': 'hand_rough'}],
          'skins': [{'name': 'hand', 'joints': [base + i for i in range(len(names))], 'skeleton': base, 'inverseBindMatrices': ibm_a}],
          'animations': [{'name': 'Poses', 'channels': ch, 'samplers': sm, 'extras': {'poses': table, 'unit': 'metre; bridge poses: origin = table surface under the cue at the groove, -Z = shot; grip poses: origin = cue axis, -Z = tip', 'ball': BALL}}],
          'accessors': acc, 'bufferViews': views, 'buffers': [{'byteLength': len(bin_)}]}
    while len(bin_) % 4: bin_.append(0)
    js['buffers'][0]['byteLength'] = len(bin_); j = json.dumps(js, separators=(',', ':'), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(bin_))); f.write(struct.pack('<II', len(j), 0x4E4F534A)); f.write(j); f.write(struct.pack('<II', len(bin_), 0x004E4942)); f.write(bytes(bin_))
    return len(j), len(bin_)

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); po = Poser(); poses = make_poses(po)
    for sd in 'LR': a, b = write(po, poses, sd, os.path.join(out, f'hand_{sd}.glb')); print(f'hand_{sd}.glb', os.path.getsize(os.path.join(out, f'hand_{sd}.glb')), 'bytes (json %d, bin %d)' % (a, b), '| poses', [p['name'] for p in poses] if sd == 'L' else '')
    # 점검용: 자세마다 numpy로 계산한 꼭짓점(게임에는 싣지 않는다)
    if len(sys.argv) > 2: np.savez(sys.argv[2], **{f"{p['name']}": po.pts(po.fk({**p['loc'], 'wrist.L': p['fore'].T @ p['hand'][0]}, root=(p['fore'], np.asarray(p['hand'][1]))), np.arange(len(po.h.P)))[po.s.vi].astype(np.float32) for p in poses})
