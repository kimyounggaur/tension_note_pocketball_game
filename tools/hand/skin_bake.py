"""2단계. hand_skin.png(피부색), hand_normal.png(요철, 접선 공간, OpenGL +Y 위), hand_rough.png(G = 거칠기)를 굽는다.
색은 MakeHuman의 피부 사진 그림(CC0)에서 시작하고, 손톱·주름·힘줄·핏줄·잔결은 픽셀마다의 3D 자리로 계산해 그린다.
쓰는 법: HAND_BUILD=BUILD_DIR python3 -I skin_bake.py SKIN.jpg OUT_DIR [피부 크기 요철 크기 거칠기 크기]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from hand_src import HandSrc, ATLAS, BUILD
from PIL import Image
from rig import MCP

def raster(s):
    """픽셀마다 어느 삼각형인지와 그 안의 자리(무게중심 좌표)"""
    A = ATLAS; tid = -np.ones((A, A), np.int32); B = np.zeros((A, A, 3), np.float32); uv = s.uv * A
    for t, tri in enumerate(s.tris):
        p = uv[tri]; x0, y0 = np.floor(p.min(0) - 0.5).astype(int); x1, y1 = np.ceil(p.max(0) + 0.5).astype(int)
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(A - 1, x1), min(A - 1, y1)
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(d) < 1e-9: continue
        b = ((X - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (Y - p[0, 1])) / d
        c = ((p[1, 0] - p[0, 0]) * (Y - p[0, 1]) - (X - p[0, 0]) * (p[1, 1] - p[0, 1])) / d
        a = 1 - b - c; m = (a >= -0.02) & (b >= -0.02) & (c >= -0.02); sub = tid[y0:y1 + 1, x0:x1 + 1]; m &= (sub < 0) | ((a > 0) & (b > 0) & (c > 0))
        sub[m] = t; B[y0:y1 + 1, x0:x1 + 1][m] = np.stack([a, b, c], -1)[m]
    return tid, B

def smooth01(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

def noise(shape, scale, seed):
    """알갱이 크기가 scale 픽셀인 잡음, 표준편차 1"""
    r = np.random.default_rng(seed); n = r.standard_normal((int(shape[0] / scale) + 3, int(shape[1] / scale) + 3)).astype(np.float32)
    n = cv2.resize(n, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)[:shape[0], :shape[1]]; return n / n.std()

def bake(skin_path, nail_faces, target_dorsal=(196, 146, 118), verbose=True):
    s = HandSrc(); h = s.h; tid, B = raster(s); m = tid >= 0; T = s.tris[tid[m]]; b = B[m][:, :, None]
    P = (s.P[T] * b).sum(1) * 1000; N = (s.N[T] * b).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True); SP = (s.uv_src[T] * b).sum(1)
    Wd = h.W[s.vi]; Wt = (Wd[T] * b).sum(1); fid = s.tri_face[tid[m]]
    A = ATLAS; img = lambda v: (lambda o: (o.__setitem__(m, v), o)[1])(np.zeros((A, A) + v.shape[1:], np.float32))
    # ---- 사진의 색
    src = cv2.imread(skin_path)[:, :, ::-1]
    src = cv2.bilateralFilter(src, 5, 14, 2.2)                                   # 키우기 전에 JPEG 얼룩을 누른다
    mp = img(SP.astype(np.float32)); col = cv2.remap(src, mp[:, :, 0] - 0.5, mp[:, :, 1] - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[m].astype(np.float32)
    J = {k: v * 1000 for k, v in h.J.items()}; mm = 1.0
    # ---- 손가락 좌표
    fw = np.stack([sum(Wt[:, h.idx[f'finger{k}-{j}.L']] for j in (1, 2, 3)) for k in range(1, 6)], 1); fing = fw.argmax(1) + 1; isf = fw.max(1) > 0.35
    hgt = np.zeros(len(P), np.float32); red = np.zeros(len(P), np.float32); dark = np.zeros(len(P), np.float32); rough = np.full(len(P), 0.56, np.float32)
    nailmask = np.zeros(len(P), np.float32); nail_u = np.zeros(len(P), np.float32); nail_v = np.zeros(len(P), np.float32)
    P0 = h.P * 1000; nf = np.load(nail_faces); fdom = h.W[h.quads].sum(1).argmax(1); info = {}
    dorsal_all = np.zeros(len(P), np.float32)
    n1 = noise((A, A), 9, 1)[m]; n2 = noise((A, A), 26, 2)[m]
    for k in range(1, 6):
        q = nf[np.char.startswith(np.array(h.names)[fdom[nf]], f'finger{k}-')]; vs = np.unique(h.quads[q]); V = P0[vs]
        a, bq, c, d = [P0[h.quads[q][:, i]] for i in range(4)]; nn = np.cross(c - a, d - bq).sum(0); nn /= np.linalg.norm(nn)
        ax = J[f'l-finger-{k}-4'] - J[f'l-finger-{k}-3']; ax -= nn * (ax @ nn); ax /= np.linalg.norm(ax); bb = np.cross(nn, ax)
        ctr = V.mean(0); lu = (V - ctr) @ ax; lv = (V - ctr) @ bb; cu, cv = (lu.max() + lu.min()) / 2, (lv.max() + lv.min()) / 2; hu, hv = (lu.max() - lu.min()) / 2, (lv.max() - lv.min()) / 2
        info[k] = dict(n=nn, ax=ax, size=(round(2 * hv, 1), round(2 * hu, 1)))
        sel = (fing == k) & isf; Pk = P[sel]
        # 꺾은선 축: 가장 가까운 점, 관절에서 잰 길이, 손가락 둘레의 각도(0 = 손등 쪽)
        js = [J[f'l-finger-{k}-{j}'] for j in (1, 2, 3, 4)]; best = np.full(len(Pk), 1e9); sarc = np.zeros(len(Pk)); cl = np.zeros_like(Pk); L0 = 0.0; Ls = [0.0]; axd = np.zeros_like(Pk)
        for i in range(3):
            d_ = js[i + 1] - js[i]; L = np.linalg.norm(d_); d_ = d_ / L; t = (Pk - js[i]) @ d_
            tc = np.clip(t, 0 if i else -40, L if i < 2 else 60); cpt = js[i] + tc[:, None] * d_; dist = np.linalg.norm(Pk - cpt, axis=1); u_ = dist < best
            best[u_] = dist[u_]; sarc[u_] = L0 + tc[u_]; cl[u_] = cpt[u_]; axd[u_] = d_; L0 += L; Ls.append(L0)
        dv = nn - axd * (axd @ nn)[:, None]; dv /= np.linalg.norm(dv, axis=1, keepdims=True); rad = Pk - cl; rad -= axd * np.einsum('ij,ij->i', rad, axd)[:, None]; rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
        ca = np.einsum('ij,ij->i', rad, dv); sa = np.einsum('ij,ij->i', rad, np.cross(axd, dv)); ang = np.arctan2(sa, ca)      # 0 = 손등 쪽, ±pi = 손바닥 쪽
        H = np.zeros(len(Pk), np.float32); Rd = np.zeros(len(Pk), np.float32); Dk = np.zeros(len(Pk), np.float32); jit = 0.55 * n1[sel] + 0.35 * n2[sel]
        big = 1.25 if k == 1 else (0.85 if k == 5 else 1.0)
        def crease(s0, off, w, amp, dors, bend, reach):
            """손가락을 가로지르는 주름 하나: s0 = 관절 자리, off = 떨어진 거리, bend = 옆으로 휘는 정도"""
            x = sarc - s0 - off * big - bend * (ang if dors else (np.abs(ang) - np.pi)) ** 2 - 0.45 * jit; aa = np.abs(ang) if dors else np.pi - np.abs(ang)
            return amp * np.exp(-(x / w) ** 2) * smooth01((reach - aa) / 0.45)
        joints_ = ((1, Ls[1], 1.0), (2, Ls[2], 0.8)) if k > 1 else ((1, Ls[1], 0.7), (2, Ls[2], 0.95))
        for jn, s0, g in joints_:
            for off, amp in ((-4.6, .14), (-3.1, .24), (-1.7, .32), (-0.4, .36), (0.9, .33), (2.2, .24), (3.6, .13)):         # 손등 쪽 주름
                c_ = crease(s0, off, 0.42, amp * g, True, 0.55 * (1 if off < 0 else -1) * -1, 1.15); H -= c_; Dk += 0.55 * c_
            H += 0.35 * g * np.exp(-((sarc - s0) / (5.5 * big)) ** 2) * smooth01((1.1 - np.abs(ang)) / 0.7)                     # 마디는 조금 불룩하다
            Rd += 0.55 * g * np.exp(-((sarc - s0) / (6.0 * big)) ** 2) * smooth01((1.25 - np.abs(ang)) / 0.8)
            for off, amp in (((-1.3, .42), (1.4, .40)) if jn == 1 else ((0.0, .45),)):                                           # 손바닥 쪽 주름
                c_ = crease(s0, off, 0.55, amp, False, 0.35, 1.35); H -= c_; Dk += 0.6 * c_; Rd += 0.6 * c_
        if k > 1:
            c_ = crease(Ls[0], 7.0, 0.7, .40, False, 0.2, 1.3); H -= c_; Dk += 0.6 * c_; Rd += 0.5 * c_                         # 손가락이 손바닥에서 갈라지는 주름
        pad = smooth01((sarc - (Ls[2] + 5)) / 9.0) * smooth01((np.abs(ang) - 1.2) / 0.8); Rd += 0.55 * pad                     # 손끝은 더 붉다
        # 손톱
        lu_, lv_ = (Pk - ctr) @ ax - cu, (Pk - ctr) @ bb - cv; hn = (Pk - ctr) @ nn; uu, vv = lu_ / (hu * 0.97), lv_ / (hv * 0.93)
        near = (np.einsum('ij,ij->i', N[sel], np.broadcast_to(nn, Pk.shape)) > 0.05) & (hn > -4.5)
        back_ = np.where(uu < 0, 2.3, 4.5); rr = (np.abs(vv) ** 3.2 + np.abs(uu) ** back_) ** (1 / 3.0)
        dist_mm = (rr - 1) * min(hu, hv); nm = smooth01((0.12 - dist_mm) / 0.30) * near
        ring = np.exp(-((dist_mm - 0.35) / 0.42) ** 2) * near; H -= 0.34 * ring * smooth01((0.75 - uu) / 0.3); Dk += 0.42 * ring * smooth01((0.85 - uu) / 0.3); Rd += 0.5 * np.exp(-((dist_mm - 1.1) / 1.0) ** 2) * near * smooth01((0.6 - uu) / 0.4)
        H = H * (1 - nm) + 0.10 * nm
        ii = np.where(sel)[0]; hgt[ii] += H; red[ii] += Rd; dark[ii] += Dk; nailmask[ii] = nm; nail_u[ii] = uu; nail_v[ii] = vv
        dorsal_all[ii] = np.cos(ang)
    # ---- 손등: 힘줄과 핏줄 몇 가닥(손가락 뿌리까지 이어 그려 경계에서 끊기지 않게)
    hand = ~((fing == 1) & isf); dorsal_all[~isf] = N[~isf][:, 1]; Ph = P[hand]; Nh = N[hand]; dors = smooth01((Nh[:, 1] - 0.15) / 0.5)
    H = np.zeros(len(Ph)); Rd = np.zeros(len(Ph)); Bl = np.zeros(len(Ph)); w0 = np.array([4.0, 0, -8.0])
    for k in (2, 3, 4, 5):
        e = np.array(MCP[k], float); a0 = w0 + np.array([(3 - k) * 3.2, 0, 0]); d = (e - a0)[[0, 2]]; L = np.linalg.norm(d); d /= L
        q = Ph[:, [0, 2]] - a0[[0, 2]]; t = q @ d; o = q @ np.array([-d[1], d[0]]) + 0.8 * np.sin(t / 17 + k)
        H += 0.50 * np.exp(-(o / 2.7) ** 2) * smooth01((t - 12) / 24) * smooth01((L + 1 - t) / 16)
        H += 0.45 * np.exp(-(((t - L) / 9) ** 2 + (o / 8) ** 2)); Rd += 0.42 * np.exp(-(((t - L) / 9) ** 2 + (o / 8) ** 2))      # 너클 머리
        for off, amp in ((-3.4, .07), (-0.8, .10), (2.0, .09)): H -= amp * np.exp(-((t - L - off - 0.4 * n1[hand]) / 0.8) ** 2) * smooth01((8 - np.abs(o)) / 4)
    veins = [[(14, -20), (10, -38), (13, -56), (8, -74)], [(10, -38), (-4, -52), (-6, -70), (-3, -86)], [(-14, -22), (-12, -40), (-20, -56), (-18, -72)], [(-12, -40), (-4, -52)], [(-14, -22), (-6, 6), (-8, 40)], [(14, -20), (10, 10), (12, 45)]]
    for vn in veins:
        pts = np.array(vn, float); best = np.full(len(Ph), 1e9); wob = np.c_[1.3 * np.sin((Ph[:, 2] + Ph[:, 0]) / 7.0), np.zeros(len(Ph))]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            d = p1 - p0; L = np.linalg.norm(d); d /= L; q = Ph[:, [0, 2]] - p0; t = np.clip(q @ d, 0, L); best = np.minimum(best, np.linalg.norm(q + wob - t[:, None] * d, axis=1))
        H += 0.19 * np.exp(-(best / 1.7) ** 2); Bl += np.exp(-(best / 1.9) ** 2)
    hgt[hand] += H * dors; red[hand] += Rd * dors; blue = np.zeros(len(P)); blue[hand] = np.clip(Bl, 0, 1) * dors
    # ---- 잔결(손톱에는 없다)
    grain = 0.016 * noise((A, A), 2.4, 3)[m] + 0.014 * noise((A, A), 4.5, 4)[m] + 0.016 * n1; hgt += grain * (1 - nailmask) * np.where(dorsal_all > 0, 1.0, 0.7)
    # ---- 색
    lab = cv2.cvtColor((np.clip(col, 0, 255) / 255).reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    core = (dorsal_all > 0.5) & (nailmask < 0.05); tgt = cv2.cvtColor((np.array(target_dorsal, np.float32) / 255).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).reshape(3)
    mean = lab[core].mean(0); L_ = lab - mean; low = cv2.GaussianBlur(img(L_), (0, 0), 60)[m] / np.maximum(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 60)[m], 1e-3)[:, None]
    lab = tgt + (L_ - low) * np.array([1.0, 0.9, 0.9]) + low * np.array([0.7, 0.6, 0.6])                                          # 사진의 잔무늬는 살리고 큰 얼룩은 누른다
    palm = smooth01((-dorsal_all + 0.15) / 0.7); lab += palm[:, None] * np.array([5.5, 3.0, -1.5])
    lab += np.clip(red, 0, 1.2)[:, None] * np.array([-2.2, 6.0, 1.6]); lab -= np.clip(dark, 0, 0.7)[:, None] * np.array([15.0, -4.0, -1.0]); lab += blue[:, None] * np.array([-1.8, -2.2, -4.2])
    lab += np.c_[1.0 * n2 + 0.8 * n1, 0.9 * noise((A, A), 34, 6)[m], 0.5 * n2]
    rgb = cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3) * 255
    bed = np.array([212, 156, 136.]); lun = np.array([222, 178, 160.]); edge = np.array([222, 198, 176.])
    nc = bed + (lun - bed) * smooth01((-0.42 - nail_u + 0.16 * nail_v ** 2 * -1) / 0.22)[:, None] * 0.8; nc = nc + (edge - nc) * smooth01((nail_u - 0.80 - 0.06 * nail_v ** 2) / 0.08)[:, None]
    nc = nc * (1 - 0.10 * smooth01((np.abs(nail_v) - 0.72) / 0.28))[:, None] * (1 + 0.012 * n1)[:, None]
    rgb = rgb * (1 - nailmask[:, None]) + nc * nailmask[:, None]
    rough = np.where(dorsal_all > 0, 0.55, 0.60) + 0.05 * np.clip(red, 0, 1) - 0.02 * n1; rough = rough * (1 - nailmask) + 0.27 * nailmask
    # ---- 높이(mm)에서 요철 그림을 만든다. 1mm에 드는 픽셀 수는 조각마다 다르다
    hi = img(hgt[:, None])[:, :, 0]; w = m.astype(np.float32); f = cv2.GaussianBlur(hi, (0, 0), 6) / np.maximum(cv2.GaussianBlur(w, (0, 0), 6), 1e-3); hi = np.where(m, hi, f)      # 조각 끝에 절벽이 생기지 않게
    e1 = s.P[s.tris[:, 1]] - s.P[s.tris[:, 0]]; e2 = s.P[s.tris[:, 2]] - s.P[s.tris[:, 0]]; a3 = np.linalg.norm(np.cross(e1, e2), axis=1) * 1e6
    u1 = (s.uv[s.tris[:, 1]] - s.uv[s.tris[:, 0]]) * A; u2 = (s.uv[s.tris[:, 2]] - s.uv[s.tris[:, 0]]) * A; a2 = np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]); ppm = np.sqrt(a2 / np.maximum(a3, 1e-9))
    pim = np.full((A, A), float(np.median(ppm)), np.float32); pim[m] = ppm[tid[m]]; pim = cv2.GaussianBlur(pim, (0, 0), 5)
    gx = cv2.Sobel(hi, cv2.CV_32F, 1, 0, ksize=3) / 8 * pim; gy = cv2.Sobel(hi, cv2.CV_32F, 0, 1, ksize=3) / 8 * pim
    nrm = np.dstack([-gx, gy, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    if verbose: print('손톱 크기(폭 x 길이, mm):', {k: v['size'] for k, v in info.items()}, '| 원본 손등 평균 RGB', col[core].mean(0).round(0), '| 높이 범위 %.2f~%.2f mm' % (hgt.min(), hgt.max()), '| 1mm에 %.2f 픽셀' % np.median(ppm))
    return dict(m=m, rgb=rgb, rough=rough, nrm=nrm, img=img, hgt=hi, nail=img(nailmask[:, None])[:, :, 0])

def dilate(im, m, n=14):
    """가장자리 색을 밖으로 번지게 해서 줄여 볼 때 바탕색이 섞이지 않게 한다"""
    im = im.astype(np.float32).copy(); w = m.astype(np.float32)
    for _ in range(n):
        k = np.ones((3, 3), np.float32); s_ = cv2.filter2D(im * w[:, :, None], -1, k, borderType=cv2.BORDER_CONSTANT).reshape(im.shape); c = cv2.filter2D(w, -1, k, borderType=cv2.BORDER_CONSTANT)
        new = (w == 0) & (c > 0); im[new] = s_[new] / c[new][:, None]; w[new] = 1
    return im, w > 0

if __name__ == '__main__':
    skin, outd = sys.argv[1], sys.argv[2]; sizes = [int(x) for x in sys.argv[3:6]] or [1024, 512, 256]; os.makedirs(outd, exist_ok=True)
    r = bake(skin, os.path.join(BUILD, 'nail_faces.npy')); m = r['m']
    c, cm = dilate(r['img'](r['rgb'].astype(np.float32)), m); mean = r['rgb'].mean(0); c[~cm] = mean
    c = np.clip(cv2.resize(c, (sizes[0],) * 2, interpolation=cv2.INTER_AREA) if sizes[0] != ATLAS else c, 0, 255).round().astype(np.uint8)
    Image.fromarray(c).quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(os.path.join(outd, 'hand_skin.png'))
    n, nm = dilate(r['nrm'], cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0); n[~nm] = (0, 0, 1); n = cv2.resize(n, (sizes[1],) * 2, interpolation=cv2.INTER_AREA); n /= np.linalg.norm(n, axis=2, keepdims=True)
    q = np.clip(np.round((n * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8); Image.fromarray(q).save(os.path.join(outd, 'hand_normal.png'))
    g, gm = dilate(r['img'](r['rough'][:, None].astype(np.float32)).reshape(ATLAS, ATLAS, 1), m); g = g.reshape(ATLAS, ATLAS); g[~gm] = 0.55; g = np.clip(cv2.resize(g, (sizes[2],) * 2, interpolation=cv2.INTER_AREA) * 255, 0, 255).round().astype(np.uint8)
    Image.fromarray(np.dstack([np.full_like(g, 255), g, np.zeros_like(g)])).save(os.path.join(outd, 'hand_rough.png'))
    for f in ('hand_skin.png', 'hand_normal.png', 'hand_rough.png'): print(f, os.path.getsize(os.path.join(outd, f)), '바이트', Image.open(os.path.join(outd, f)).size)
