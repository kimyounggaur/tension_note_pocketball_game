'use strict';
// 손 에셋 점검(다른 꾸러미 없이 Node만으로 돈다). 쓰는 법: node tools/hand/verify_glb.cjs [assets/hand]
// GLB를 직접 읽어 그물·무게·뼈대·자세 표가 게임의 읽개(index.html의 HANDS 칸)가 기대하는 꼴인지 보고, 자세마다 피부를 계산해 판을 뚫지 않는지, 쥔 손이 큐에 닿는지 잰다.
const fs = require('fs');
const path = require('path');
const FILES = ['hand_L.glb', 'hand_R.glb', 'hand_skin.png', 'hand_normal.png', 'hand_rough.png'];
const SIZE = { 'hand_skin.png': 1024, 'hand_normal.png': 512, 'hand_rough.png': 256 };
const POSES = ['rest', 'bridge0', 'bridge1', 'bridge2', 'bridge3', 'bridge4', 'bridge5', 'bridge6', 'hover', 'grip', 'grip_half', 'grip_open'];
const LIMIT = 900 * 1000;   // 다섯 파일을 합친 바이트 한도

function readGlb(buf) {
  const jl = buf.readUInt32LE(12), js = JSON.parse(buf.toString('utf8', 20, 20 + jl)), bin = buf.subarray(28 + jl, 28 + jl + buf.readUInt32LE(20 + jl));
  const TY = { 5121: Uint8Array, 5123: Uint16Array, 5126: Float32Array }, N = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
  const acc = (i) => { const a = js.accessors[i], v = js.bufferViews[a.bufferView], o = (v.byteOffset || 0) + (a.byteOffset || 0), n = a.count * N[a.type], T = TY[a.componentType]; if (o + n * T.BYTES_PER_ELEMENT > bin.length) throw new Error('자료 ' + i + '번이 파일 끝을 넘는다'); return new T(bin.buffer.slice(bin.byteOffset + o, bin.byteOffset + o + n * T.BYTES_PER_ELEMENT)); };
  return { js, acc, head: [buf.readUInt32LE(0), buf.readUInt32LE(4), buf.readUInt32LE(8)] };
}
const rot = (q, v) => { const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]); return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx]; };
const mul = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];

function load(file) {
  const g = readGlb(fs.readFileSync(file)), { js, acc } = g, p = js.meshes[0].primitives[0], at = p.attributes, sk = js.skins[0], an = js.animations[0];
  const bones = sk.joints.map((n) => ({ name: js.nodes[n].name, t: js.nodes[n].translation || [0, 0, 0], node: n, parent: -1 }));
  bones.forEach((b, i) => (js.nodes[b.node].children || []).forEach((c) => { const k = bones.findIndex((x) => x.node === c); if (k >= 0) bones[k].parent = i; }));
  const ch = (b, what) => { const c = an.channels.find((x) => x.target.node === b.node && x.target.path === what); return c && an.samplers[c.sampler]; };
  return Object.assign(g, { pos: acc(at.POSITION), nrm: acc(at.NORMAL), tan: acc(at.TANGENT), uv: acc(at.TEXCOORD_0), jnt: acc(at.JOINTS_0), wgt: acc(at.WEIGHTS_0), idx: acc(p.indices), ibm: acc(sk.inverseBindMatrices), bones, table: an.extras.poses, times: acc(an.samplers[0].input), step: an.samplers.every((s) => s.interpolation === 'STEP'), rots: bones.map((b) => acc(ch(b, 'rotation').output)), root: acc(ch(bones[0], 'translation').output) });
}
// k번 자세의 꼭짓점(선형 혼합 스키닝)
function skin(g, k) {
  const G = []; g.bones.forEach((b, i) => { const q = Array.from(g.rots[i].subarray(k * 4, k * 4 + 4)), t = i === 0 ? Array.from(g.root.subarray(k * 3, k * 3 + 3)) : b.t; if (b.parent < 0) G[i] = { q, t }; else { const P = G[b.parent], r = rot(P.q, t); G[i] = { q: mul(P.q, q), t: [P.t[0] + r[0], P.t[1] + r[1], P.t[2] + r[2]] }; } });
  const n = g.pos.length / 3, out = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 4; c++) { const w = g.wgt[i * 4 + c] / 255; if (!w) continue; const j = g.jnt[i * 4 + c], v = [0, 1, 2].map((a) => g.pos[i * 3 + a] + g.ibm[j * 16 + 12 + a]), r = rot(G[j].q, v); for (let a = 0; a < 3; a++) out[i * 3 + a] += w * (r[a] + G[j].t[a]); }
  return out;
}

function check(dir) {
  const out = [], ok = (name, cond) => out.push([name, !!cond]), size = {}; let L = null, R = null, info = '';
  FILES.forEach((f) => { const p = path.join(dir, f); size[f] = fs.existsSync(p) ? fs.statSync(p).size : 0; ok(f + ' 있음', size[f] > 0); });
  if (out.some((o) => !o[1])) return { pass: out.filter((o) => o[1]).length, total: out.length, failures: out.filter((o) => !o[1]).map((o) => o[0]), info: '파일이 모자란다', bytes: 0 };
  const bytes = FILES.reduce((s, f) => s + size[f], 0); ok('다섯 파일의 합이 ' + LIMIT / 1000 + 'KB 이하(' + Math.round(bytes / 1000) + 'KB)', bytes <= LIMIT);
  for (const f of Object.keys(SIZE)) { const b = fs.readFileSync(path.join(dir, f)); ok(f + ' PNG ' + SIZE[f] + '×' + SIZE[f], b.toString('latin1', 1, 4) === 'PNG' && b.readUInt32BE(16) === SIZE[f] && b.readUInt32BE(20) === SIZE[f]); }
  { const p = path.join(dir, 'hand_howto.png'), b = fs.existsSync(p) ? fs.readFileSync(p) : null; ok('룰북 사진 hand_howto.png 960×400, 100KB 이하(' + (b ? Math.round(b.length / 1000) : 0) + 'KB)', b && b.toString('latin1', 1, 4) === 'PNG' && b.readUInt32BE(16) === 960 && b.readUInt32BE(20) === 400 && b.length <= 100000); }
  const near = (a, b, e) => Math.abs(a - b) <= e;
  for (const s of ['L', 'R']) try {
    const n = '손 ' + s + ': ', g = load(path.join(dir, 'hand_' + s + '.glb')), nv = g.pos.length / 3; if (s === 'L') L = g; else R = g;
    ok(n + 'glTF 2.0 머리말과 길이', g.head[0] === 0x46546c67 && g.head[1] === 2 && g.head[2] === size['hand_' + s + '.glb']);
    ok(n + '그림은 옆 파일 셋', g.js.images.map((i) => i.uri).join() === FILES.slice(2).join()); ok(n + '바깥 자료 없음', g.js.buffers.length === 1 && !g.js.buffers[0].uri);
    ok(n + 'CC0 표시', /CC0/.test(g.js.asset.copyright || ''));
    ok(n + '삼각형 3446', g.idx.length === 3446 * 3); ok(n + '꼭짓점 번호가 범위 안', g.idx.every((i) => i < nv)); ok(n + '뼈 22', g.bones.length === 22);
    let w = true, u = true, t = true, uv = true; for (let i = 0; i < nv; i++) { w = w && g.wgt[i * 4] + g.wgt[i * 4 + 1] + g.wgt[i * 4 + 2] + g.wgt[i * 4 + 3] === 255 && [0, 1, 2, 3].every((c) => g.jnt[i * 4 + c] < 22); u = u && near(Math.hypot(g.nrm[i * 3], g.nrm[i * 3 + 1], g.nrm[i * 3 + 2]), 1, 1e-3); t = t && near(Math.hypot(g.tan[i * 4], g.tan[i * 4 + 1], g.tan[i * 4 + 2]), 1, 1e-3) && Math.abs(g.tan[i * 4 + 3]) === 1; uv = uv && g.uv[i * 2] >= 0 && g.uv[i * 2] <= 1 && g.uv[i * 2 + 1] >= 0 && g.uv[i * 2 + 1] <= 1; }
    ok(n + '무게 합 255, 뼈 번호', w); ok(n + '법선 길이 1', u); ok(n + '접선 길이 1, 부호 ±1', t); ok(n + 'UV 0~1', uv);
    ok(n + '역바인드 행렬이 뼈 자리와 맞음', g.bones.every((b, i) => { const p = [0, 0, 0]; for (let k = i; k >= 0; k = g.bones[k].parent) for (let a = 0; a < 3; a++) p[a] += g.bones[k].t[a]; return [0, 1, 2].every((a) => near(p[a], -g.ibm[i * 16 + 12 + a], 1e-5)); }));
    ok(n + '부모 뼈가 앞에 온다', g.bones.every((b, i) => b.parent < i)); ok(n + '자세 12개, 1초 간격, 계단식', g.step && g.times.length === 12 && g.times.every((x, i) => x === i) && g.table.map((p) => p.name).join() === POSES.join());
    ok(n + '회전 길이 1', g.rots.every((r) => { for (let k = 0; k < 12; k++) if (!near(Math.hypot(r[k * 4], r[k * 4 + 1], r[k * 4 + 2], r[k * 4 + 3]), 1, 1e-4)) return false; return true; }));
    const br = g.table.filter((p) => /^bridge\d/.test(p.name)); ok(n + '홈 높이가 차례로 높아진다', br.every((p, i) => !i || p.rest > br[i - 1].rest)); ok(n + '자세마다 몸을 대신하는 구 22개', br.every((p) => p.body.length === 22 && p.body.every((b) => b.length === 4)));
    if (s === 'L') info = '꼭짓점 ' + nv + ' · 삼각형 ' + g.idx.length / 3 + ' · 뼈 22 · 자세 12 · 홈 높이 ' + br[0].rest.toFixed(2) + '~' + br[br.length - 1].rest.toFixed(2) + '(공 지름) · ' + Math.round(bytes / 1000) + 'KB';
    br.forEach((p) => { const v = skin(g, p.t); let lo = 1; for (let i = 0; i < nv; i++) lo = Math.min(lo, v[i * 3 + 1]); ok(n + p.name + ' 가장 낮은 살이 판에 닿는다(' + (lo * 1000).toFixed(1) + 'mm)', lo > -0.0015 && lo < 0.0005); });
    { const v = skin(g, g.table.find((p) => p.name === 'grip').t); let d = 1; for (let i = 0; i < nv; i++) if (Math.abs(v[i * 3 + 2]) < 0.06) d = Math.min(d, Math.hypot(v[i * 3], v[i * 3 + 1])); ok(n + '쥔 손의 살이 큐(반지름 10.8mm)에 닿는다(' + (d * 1000).toFixed(1) + 'mm)', d > 0.0085 && d < 0.0118); }
  } catch (e) { ok('손 ' + s + ': 읽다가 멈춤(' + e.message + ')', false); }
  ok('오른손은 왼손의 거울상', L && R && L.pos.length === R.pos.length && L.pos.every((x, i) => near(x, i % 3 ? R.pos[i] : -R.pos[i], 1e-7)) && L.wgt.every((x, i) => x === R.wgt[i]) && L.jnt.every((x, i) => x === R.jnt[i]));
  return { pass: out.filter((o) => o[1]).length, total: out.length, failures: out.filter((o) => !o[1]).map((o) => o[0]), info, bytes, list: out };
}
// 손을 놓을 자리(게임의 HANDS 칸을 그대로 돌린다). code = HANDS 칸의 글자. 정해 둔 배치와 씨앗이 같은 무작위 배치 400개에서 규칙을 본다
function spots(code, dir) {
  const out = [], ok = (name, cond) => out.push([name, !!cond]), H = new Function(code + '\nreturn HANDS;')(), b = fs.readFileSync(path.join(dir, 'hand_L.glb'));
  const g = H.HAND.parse(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), fam = Object.values(g.poses).filter((p) => /^bridge\d/.test(p.name)).sort((x, y) => x.rest - y.rest), D = Math.PI / 180;
  const t = { W: 10, H: 16, C: 0.6, F: 1.3, top: 0.8 }, pockets = [[0, 0], [10, 0], [0, 16], [10, 16], [0, 8], [10, 8]].map(([x, y]) => ({ x, y })), BACK = 0.53;
  const find = (c, aim, balls, o) => H.HAND_SPOT.find(Object.assign({ t, c, aim, balls, tipH: 0.5, back: BACK, tilt: 7 * D, fam, want: 0.87, pockets }, o));
  const near = (c, aim, balls, s) => { const dx = Math.sin(aim), dy = -Math.cos(aim), k = Math.cos(s.yaw), n = Math.sin(s.yaw); let m = 9; for (const p of H.HAND_SPOT.body(fam, s.rest)) { const lx = p[0] * k + p[2] * n, lz = -p[0] * n + p[2] * k, x = c.x - dx * (s.db + lz) - dy * lx, y = c.y - dy * (s.db + lz) + dx * lx; for (const q of balls) m = Math.min(m, Math.hypot(q.x - x, q.y - y, 0.5 - p[1] - s.base) - p[3] - 0.5); } return m; };
  let s = find({ x: 5, y: 8 }, 0, []); ok('빈 판 가운데에서는 펠트에 놓인다', s && s.base === 0); s = find({ x: 5, y: 13.4 }, 4 * D, []); ok('시작 자리에서는 나무 테두리에 놓인다', s && s.base === 0.8);
  ok('수구 바로 뒤에 공이 붙어 큐가 48°로 서면 손을 놓지 않는다', find({ x: 5, y: 8 }, 0, [{ id: 1, x: 5, y: 9.02 }], { tilt: 48 * D }) === null);
  { const lo = find({ x: 5, y: 8 }, 0, [], { tipH: 0.28, want: 0.745 }), hi = find({ x: 5, y: 8 }, 0, [], { tipH: 0.72, want: 1.06 }); ok('밀기에서 끌기보다 홈이 높다', lo && hi && hi.rest > lo.rest + 0.1); }
  let seed = 20261224, n = 0; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, bad = { 앞: 0, 겹침: 0, 기울기: 0, 홈: 0, 다름: 0 };
  for (let i = 0; i < 400; i++) { const all = []; while (all.length < 9) { const q = { id: all.length, x: 0.6 + rnd() * 8.8, y: 0.6 + rnd() * 14.8 }; if (all.every((p) => Math.hypot(p.x - q.x, p.y - q.y) > 1.02)) all.push(q); } const c = all[0], aim = rnd() * Math.PI * 2, rest = all.slice(1), r = find(c, aim, rest); if (!r) continue; n++;
    if (r.db < BACK + 2.55 * Math.cos(r.tilt) + 0.1) bad.앞++; if (near(c, aim, rest, r) < -0.05) bad.겹침++; if (!(r.tilt >= 7 * D - 1e-9 && r.tilt <= 47 * D + 1e-9)) bad.기울기++; if (Math.abs(0.5 + (r.db - BACK) * Math.tan(r.tilt) - r.base - r.rest) > 1e-6 || r.rest < fam[0].rest - 1e-6 || r.rest > fam[fam.length - 1].rest + 1e-6) bad.홈++; const q = find(c, aim, rest); if (q.db !== r.db || q.yaw !== r.yaw || q.base !== r.base) bad.다름++; }
  ok('무작위 배치에서 자리를 찾는다(' + n + '/400)', n > 200 && n < 400); ok('끝까지 당겨도 큐 끝이 손 앞에 남는다', !bad.앞); ok('손이 공과 겹치지 않는다', !bad.겹침); ok('큐 기울기가 필요한 값 이상, 47° 이하', !bad.기울기); ok('큐가 홈의 높이를 지난다', !bad.홈); ok('같은 배치면 같은 자리', !bad.다름);
  return { pass: out.filter((o) => o[1]).length, total: out.length, failures: out.filter((o) => !o[1]).map((o) => o[0]), found: n, list: out };
}
module.exports = { check, spots, FILES };
if (require.main === module) {
  const r = check(process.argv[2] || path.join(__dirname, '../../assets/hand')); console.log('손 에셋 점검 · ' + r.info + ' · 통과 ' + r.pass + '/' + r.total);
  r.failures.forEach((f) => console.log('  실패: ' + f)); if (process.argv.includes('--all')) (r.list || []).forEach((o) => console.log((o[1] ? '  통과 ' : '  실패 ') + o[0])); process.exitCode = r.failures.length ? 1 : 0;
}
