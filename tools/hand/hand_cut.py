"""1단계. MakeHuman / MPFB 2(CC0)의 기본 몸에서 왼손과 팔뚝만 잘라 낸다(미터, 기본 뼈대의 손 뼈와 무게 포함).
에셋 파일은 자료로만 읽는다.  쓰는 법: python3 -I hand_cut.py MPFB_DATA_DIR FINGERNAILS.jpg BUILD_DIR
MPFB_DATA_DIR = mpfb2 저장소의 src/mpfb/data,  FINGERNAILS.jpg = MPFB의 손톱 마스크(mpfb_fingernails.jpg)
만드는 파일: BUILD_DIR/hand_raw.npz, BUILD_DIR/nail_faces.npy
좌표: +X = 사람의 왼쪽, +Y = 위, +Z = 앞."""
import gzip, json, os, sys, collections
import numpy as np

def load_obj(path):
    V, VT, groups, cur = [], [], collections.OrderedDict(), None
    for line in open(path):
        if line.startswith('v '): V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('vt '): VT.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('g '): cur = line.split(None, 1)[1].strip(); groups.setdefault(cur, [])
        elif line.startswith('f '):
            groups[cur].append([tuple((int(a) - 1) if a else -1 for a in t.split('/')[:2]) for t in line.split()[1:]])
    return np.array(V, dtype=np.float64), np.array(VT, dtype=np.float64), groups

def load_target(data, rel):
    off = {}
    with gzip.open(os.path.join(data, 'targets/macrodetails', rel), 'rt') as f:
        for line in f:
            p = line.split()
            if len(p) == 4 and not line.startswith('#'): off[int(p[0])] = (float(p[1]), float(p[2]), float(p[3]))
    return off

def macro(female=0.5):
    """젊은 어른(25세), 보통 근육과 몸무게, 세 인종 목표를 3분의 1씩"""
    out = []
    for g, w in (('female', female), ('male', 1 - female)):
        if w <= 0: continue
        out.append((f'universal-{g}-young-averagemuscle-averageweight.target.gz', w))
        for r in ('african', 'asian', 'caucasian'): out.append((f'{r}-{g}-young.target.gz', w / 3))
    return out

HAND_BONES = ['lowerarm01.L', 'lowerarm02.L', 'wrist.L'] + [f'metacarpal{k}.L' for k in range(1, 5)] + [f'finger{k}-{j}.L' for k in range(1, 6) for j in range(1, 4)]

def build(data, female=0.5, forearm_keep=0.13):
    V, VT, groups = load_obj(os.path.join(data, '3dobjs/base.obj'))
    for rel, w in macro(female):
        for i, d in load_target(data, rel).items(): V[i] += w * np.array(d)
    V *= 0.1                                                    # 데시미터 → 미터
    J = {g[6:]: V[sorted({i for f in fs for i, _ in f})].mean(0) for g, fs in groups.items() if g.startswith('joint-')}
    rig = json.load(open(os.path.join(data, 'rigs/standard/rig.default.json')))
    W = json.load(open(os.path.join(data, 'rigs/standard/weights.default.json')))['weights']
    def where(d):
        if d['strategy'] == 'CUBE': return J[d['cube_name'][6:]]
        if d['strategy'] == 'MEAN': return V[d['vertex_indices']].mean(0)
        if d['strategy'] == 'VERTEX': return V[d['vertex_index']]
        raise ValueError(d['strategy'])
    bones = []
    for n in HAND_BONES:
        b = rig[n]
        bones.append({'name': n, 'parent': b['parent'], 'head': where(b['head']), 'tail': where(b['tail']), 'roll': b['roll']})
    names = [b['name'] for b in bones]
    dense = np.zeros((len(V), len(names)))
    for k, n in enumerate(names):
        for i, x in W.get(n, []): dense[int(i), k] = float(x)
    # 꼭짓점마다 모든 뼈의 무게 합(팔꿈치 아래에 얼마나 속하는지 보려고)
    total = np.zeros(len(V))
    for n, lst in W.items():
        for i, x in lst: total[int(i)] += float(x)
    arm = dense.sum(1)
    wrist, elbow = J['l-hand'], J['l-elbow']
    ax = (elbow - wrist) / np.linalg.norm(elbow - wrist)        # 손목에서 팔꿈치 쪽으로
    s = (V - wrist) @ ax
    keep = (arm > 0.5 * np.maximum(total, 1e-9)) & (s < forearm_keep)
    body = groups['body']
    faces = [f for f in body if all(keep[i] for i, _ in f)]
    used = sorted({i for f in faces for i, _ in f})
    return dict(V=V, VT=VT, faces=faces, used=np.array(used), keep=keep, J=J, bones=bones, names=names, dense=dense, total=total, wrist=wrist, elbow=elbow, ax=ax)

if __name__ == '__main__':
    data, mask, build_dir = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(build_dir, exist_ok=True); out = os.path.join(build_dir, 'hand_raw.npz')
    m = build(data)
    V, used, faces, J = m['V'], m['used'], m['faces'], m['J']
    quads = sum(1 for f in faces if len(f) == 4); tris = sum(1 for f in faces if len(f) == 3)
    print('손과 팔뚝: 꼭짓점', len(used), '| 면', len(faces), '(사각 %d, 삼각 %d) → 삼각형 %d' % (quads, tris, quads * 2 + tris))
    P = V[used]
    w, e = m['wrist'], m['elbow']
    tip3 = J['l-finger-3-4']
    print('팔뚝(팔꿈치→손목) %.1f mm | 손 길이(손목→중지 끝) %.1f mm' % (np.linalg.norm(e - w) * 1000, np.linalg.norm(tip3 - w) * 1000))
    k2, k5 = J['l-finger-2-1'], J['l-finger-5-1']
    print('너클 폭(검지→새끼, 관절 가운데) %.1f mm | 뼈 %d' % (np.linalg.norm(k2 - k5) * 1000, len(m['names'])))
    np.savez(out, V=V, VT=m['VT'], used=used, keep=m['keep'], dense=m['dense'], names=np.array(m['names']),
             faces=np.array([[i for i, _ in f] + ([-1] if len(f) == 3 else []) for f in faces]),
             face_uv=np.array([[t for _, t in f] + ([-1] if len(f) == 3 else []) for f in faces]),
             heads=np.array([b['head'] for b in m['bones']]), tails=np.array([b['tail'] for b in m['bones']]),
             parents=np.array([b['parent'] or '' for b in m['bones']]), rolls=np.array([b['roll'] for b in m['bones']]),
             jnames=np.array(sorted(J)), jpos=np.array([J[k] for k in sorted(J)]))
    # 손톱 면: 면 한가운데가 손톱 마스크의 밝은 자리(128 초과)에 놓인 면
    import cv2
    im = cv2.imread(mask, 0); H, W_ = im.shape; uv = np.array([[m['VT'][t] for _, t in f] for f in faces]).mean(1)
    v = im[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W_).astype(int), 0, W_ - 1)]; nails = np.where(v > 128)[0]
    np.save(os.path.join(build_dir, 'nail_faces.npy'), nails); print('손톱 면', len(nails), '| 저장', out)
