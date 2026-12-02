'use strict';
// 텐션 포켓볼 3D 단계 점검. 쓰는 법: node tools/step_check3d.cjs [index.html]
// 스크립트 칸을 읽어 엔진 일곱 칸이 v1.0과 같은지 보고, 엔진 검사(이론·흐름)를 Node에서 돌리고, 화면 칸과 APP 칸의 문법과 규칙을 본다.
// 3D 그림은 브라우저에서만 돈다. 3D 자가검사는 index.html#test의 검사 줄로 본다.
const fs = require('fs');
const vm = require('vm');
const crypto = require('crypto');
const ENGINE = 'b35c7a7ceb1be936c384f65a7338990096473ae5b270b5773efcf2667ee050a0';   // v1.0(77fef59) 엔진 일곱 칸을 줄바꿈으로 이은 글자의 sha256
const GOLDEN = 'e74e420881071824b82f2979de52d946ab2ef37f6b3971e3a0a8449e3d9b12f1';   // 3D 설계서 둘째 스파이크 = 단계 S4
const THREE_URL = 'https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js';
const file = process.argv.slice(2).find((a) => !a.startsWith('--')) || 'index.html';
const text = fs.readFileSync(file, 'utf8');
const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');
const errors = [];
// 지문: 줄 끝 공백과 빈 줄, 줄바꿈 꼴을 무시한 sha256. 공백만 다르면 지문이 같다.
const norm = text.replace(/\r\n?/g, '\n').split('\n').map((l) => l.replace(/[ \t]+$/, '')).filter((l) => l !== '').join('\n');
const blocks = [...text.replace(/\r\n?/g, '\n').matchAll(/<script>\n?([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const engine = blocks.slice(0, 7);
const rest = blocks.slice(7);
const kindOf = (b) => (/^\/\* 텐션포켓볼 3D 화면 \(VIEW3D\)/.test(b) ? 'VIEW3D' : /^\/\* 텐션포켓볼 2D 화면 \(VIEW2D\)/.test(b) ? 'VIEW2D' : /function snap\(\)/.test(b) ? 'APP_CORE' : /const tbl = \$\('tbl'\);/.test(b) ? 'APP' : '?');
const kinds = rest.map(kindOf);
const app = rest[rest.length - 1] || '';
if (engine.length < 7) errors.push('스크립트 칸이 ' + blocks.length + '개다');
const engineSame = engine.length === 7 && sha(engine.join('\n')) === ENGINE;
if (engine.length === 7 && !engineSame) errors.push('엔진 일곱 칸이 v1.0과 다르다(엔진은 고치지 않는다)');
const order = kinds.join(' ');
const okOrders = ['APP', 'VIEW2D APP', 'VIEW2D APP_CORE', 'VIEW3D VIEW2D APP_CORE'];
if (!okOrders.includes(order)) errors.push('엔진 뒤 칸의 차례가 「' + order + '」다(' + okOrders.join(' / ') + ' 가운데 하나여야 한다)');
// 엔진 모듈을 페이지와 같은 차례로 한 맥락에 올리고 검사를 돌린다. 나머지 칸은 문법만 본다.
const ctx = vm.createContext({ console: { log() {}, warn() {}, error() {} }, Math, JSON, Date, Array, Object, Set, Map, Number, String, Boolean, RegExp, Error, Float32Array, Uint8Array, Infinity, NaN, isFinite, parseInt, parseFloat });
engine.forEach((b, i) => { try { vm.runInContext(b, ctx, { filename: 'engine' + i }); } catch (e) { errors.push('엔진 ' + i + ' 실행 오류: ' + e.message); } });
rest.forEach((b, i) => { try { new vm.Script(b, { filename: kinds[i] }); } catch (e) { errors.push(kinds[i] + ' 문법 오류: ' + e.message); } });
let th = null, fl = null;
try { th = vm.runInContext('runTheoryTests(TP)', ctx); } catch (e) { errors.push('이론 검사를 못 돌렸다: ' + e.message); }
try { fl = vm.runInContext('runFlowTests(TP, SEEDS, FLOW, PHYS, STORE)', ctx); } catch (e) { errors.push('흐름 검사를 못 돌렸다: ' + e.message); }
if (th && th.pass !== th.total) errors.push('이론 검사 실패 ' + (th.total - th.pass) + '개');
if (fl && fl.pass !== fl.total) errors.push('흐름 검사 실패 ' + (fl.total - fl.pass) + '개');
// 파일 규칙
const threeTag = /<script id="three-js" async src="https:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/three\.js\/r128\/three\.min\.js"><\/script>/.test(text);
const urls = (text.match(/https?:\/\/[^\s"'<>)]+/g) || []).filter((u) => u !== 'http://www.w3.org/2000/svg');
const wired = /VIEW3D\.create\(/.test(app);
if (threeTag ? !(urls.length === 1 && urls[0] === THREE_URL) : urls.length) errors.push('외부 주소: ' + (urls.join(' ') || '없음') + (threeTag ? '(three.js r128 하나여야 한다)' : '(three.js 태그 전에는 0이어야 한다)'));
if (wired !== threeTag) errors.push(wired ? 'APP_CORE가 VIEW3D를 쓰는데 three.js 태그가 없다' : 'three.js 태그가 있는데 APP_CORE가 VIEW3D를 쓰지 않는다');
const modeAssign = (text.match(/\bS\.mode\s*=[^=]/g) || []).length;
if (modeAssign !== 1) errors.push('S.mode 대입이 ' + modeAssign + '곳이다(setState 한 곳이어야 한다)');
const emoji = (text.match(/\p{Extended_Pictographic}/gu) || []).length;
if (emoji) errors.push('이모지 ' + emoji + '개');
if (kinds.includes('APP_CORE') && /\btbl\b/.test(app)) errors.push('APP_CORE가 SVG 판(tbl)을 직접 만진다(판 그림은 VIEW2D의 일이다)');
if (kinds.includes('VIEW3D') && !kinds.includes('VIEW2D')) errors.push('VIEW3D만 있고 VIEW2D가 없다');
// 단계
const stage = order === 'APP' ? 'S0' : order === 'VIEW2D APP' ? 'S1' : order === 'VIEW2D APP_CORE' ? 'S2' : order === 'VIEW3D VIEW2D APP_CORE' ? (threeTag && wired ? 'S4' : 'S3') : '?';
const h = sha(text);
const line = ['3D 단계 점검', '단계 ' + stage, '칸 ' + blocks.length + '(엔진 7' + (kinds.length ? ' · ' + kinds.join(' · ') : '') + ')', '엔진 ' + (engineSame ? 'v1.0과 같음' : '다름'),
  '이론 ' + (th ? th.pass + '/' + th.total : '—'), '흐름 ' + (fl ? fl.pass + '/' + fl.total : '—'), '외부 주소 ' + urls.length, '오류 ' + errors.length,
  '지문 ' + sha(norm).slice(0, 12), 'sha256 ' + h.slice(0, 12) + (h === GOLDEN ? '(골든과 같음)' : '')].join(' · ');
console.log(line);
errors.forEach((e) => console.log('  오류: ' + e));
process.exitCode = errors.length ? 1 : 0;
