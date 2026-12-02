'use strict';
// 텐션 포켓볼 단계 점검. 쓰는 법: node tools/step_check.cjs [index.html] [--scenes] [--answers]
// index.html의 스크립트 칸 여덟 개를 읽어, 채워진 모듈을 Node에서 올리고 있는 검사를 돌린다. 브라우저도 다른 꾸러미도 필요 없다.
const fs = require('fs');
const vm = require('vm');
const crypto = require('crypto');
const GOLDEN = 'b68a607401fc90135325a6ec30dd4f596386e897fa80b765eea9faef54fe1db5';
const NAMES = ['THEORY', 'SEEDS', 'FLOW', 'PHYS', 'STORE', 'TESTS_THEORY', 'TESTS_FLOW', 'APP'];
const args = process.argv.slice(2);
const file = args.find((a) => !a.startsWith('--')) || 'index.html';
const text = fs.readFileSync(file, 'utf8');
const sha = (s) => crypto.createHash('sha256').update(s).digest('hex');
const out = [];
const errors = [];

// 지문: 줄 끝 공백과 빈 줄, 줄바꿈 꼴을 무시한 sha256. 공백만 다르면 지문이 같다.
const norm = text.replace(/\r\n?/g, '\n').split('\n').map((l) => l.replace(/[ \t]+$/, '')).filter((l) => l !== '').join('\n');
const blocks = [];
const re = /<script>\n?([\s\S]*?)<\/script>/g;
let m;
while ((m = re.exec(text))) blocks.push(m[1]);
if (blocks.length !== NAMES.length) errors.push('스크립트 칸이 ' + blocks.length + '개다(8개여야 한다)');
const empty = [];
const filled = {};
NAMES.forEach((n, i) => {
  const b = blocks[i];
  if (b === undefined) return;
  if (b.trim() === '/*@@' + n + '@@*/') empty.push(n);
  else if (b.includes('/*@@')) errors.push(n + ' 칸에 다른 자리표시자가 남았다');
  else filled[n] = b;
});
out.push('남은 자리 ' + empty.length + (empty.length ? '(' + empty.join(' ') + ')' : ''));

// 모듈 일곱 칸은 페이지와 같은 차례로 한 맥락에 올린다. APP은 문법만 본다.
const ctx = vm.createContext({ console: { log() {}, warn() {}, error() {} }, Math, JSON, Date, Array, Object, Set, Map, Number, String, Boolean, RegExp, Error, Float32Array, Infinity, NaN, isFinite, parseFloat, parseInt });
for (const n of NAMES.slice(0, 7)) {
  if (!filled[n]) continue;
  try { vm.runInContext(filled[n], ctx, { filename: n }); } catch (e) { errors.push(n + ' 실행 오류: ' + e.message); }
}
if (filled.APP) { try { new vm.Script(filled.APP, { filename: 'APP' }); } catch (e) { errors.push('APP 문법 오류: ' + e.message); } }
const has = (expr) => { try { return vm.runInContext(expr, ctx); } catch (e) { return false; } };
let th = null, fl = null;
if (has('typeof runTheoryTests === "function" && typeof TP === "object"')) {
  try { th = vm.runInContext('runTheoryTests(TP)', ctx); } catch (e) { errors.push('이론 검사 오류: ' + e.message); }
}
if (has('typeof runFlowTests === "function" && [typeof TP, typeof SEEDS, typeof FLOW, typeof PHYS, typeof STORE].every((t) => t === "object")')) {
  try { fl = vm.runInContext('runFlowTests(TP, SEEDS, FLOW, PHYS, STORE)', ctx); } catch (e) { errors.push('흐름 검사 오류: ' + e.message); }
}
out.push('이론 ' + (th ? th.pass + '/' + th.total : '—'));
out.push('흐름 ' + (fl ? fl.pass + '/' + fl.total : '—'));

// 파일 전체의 규칙: 모드 대입은 한 곳, 이모지 0, 외부 주소 0(SVG 이름공간만), 소스 안의 </script 0
const modeAssign = (text.match(/S\.mode\s*=[^=]/g) || []).length;
const emoji = (text.match(/\p{Extended_Pictographic}/gu) || []).length;
const urls = (text.match(/https?:\/\/[^\s"'<>)]+/g) || []).filter((u) => u !== 'http://www.w3.org/2000/svg');
if (filled.APP && modeAssign !== 1) errors.push('S.mode 대입이 ' + modeAssign + '곳이다(1곳이어야 한다)');
if (emoji) errors.push('이모지 ' + emoji + '개');
if (urls.length) errors.push('외부 주소 ' + urls.join(' '));
if (th && th.pass !== th.total) errors.push('이론 검사 실패 ' + (th.total - th.pass) + '개: ' + th.failures.slice(0, 3).join(' / '));
if (fl && fl.pass !== fl.total) errors.push('흐름 검사 실패 ' + (fl.total - fl.pass) + '개: ' + fl.failures.slice(0, 3).join(' / '));
out.push('오류 ' + errors.length);
out.push('지문 ' + sha(norm).slice(0, 12));
const exact = sha(text);
out.push('sha256 ' + exact.slice(0, 12) + (exact === GOLDEN ? ' 골든과 같음' : ''));
console.log('단계 점검 · ' + out.join(' · '));

// 장면 전수(--scenes): 손으로 만들 수 있는 판단 상태마다 모든 부르기를 넣어 본다. THEORY, SEEDS, FLOW가 있어야 한다.
if (args.includes('--scenes')) {
  if (!has('typeof TP === "object" && typeof SEEDS === "object" && typeof FLOW === "object"')) console.log('장면 전수 · THEORY, SEEDS, FLOW가 아직 없다');
  else {
    const F = has('FLOW'), S = has('SEEDS'), T = has('TP');
    const BAD = /[A-Za-z0-9♯♭)](은|는|이|가|을|를|과|와|으로|로|이에요|예요|이나|나|랑|이랑)(?![가-힣])/;
    const callsOf = (md) => {
      const r = [];
      if (md.ask === 'combo') {
        for (const a of md.balls) { r.push({ balls: [a], spin: 0 }); for (const b of md.balls) if (b !== a) { r.push({ balls: [a, b], spin: 0 }); for (const c of md.balls) if (c !== a && c !== b) r.push({ balls: [a, b, c], spin: 0 }); } }
        return r;
      }
      for (let n = 1; n <= 15; n++) for (const s of [0, -1, 1]) r.push({ balls: [n], spin: s });
      return r;
    };
    const madeEvents = (md, call) => (md.ask === 'combo'
      ? [{ type: 'hit', a: 0, b: call.balls[0], t: 0.2 }].concat(call.balls.slice(1).map((n, i) => ({ type: 'hit', a: call.balls[i], b: n, t: 0.4 + 0.2 * i })), [{ type: 'pot', id: call.balls[call.balls.length - 1], t: 1.5 }])
      : [{ type: 'pot', id: call.balls[0], t: 1 }]);
    let scenes = 0, transitions = 0;
    const problems = [];
    const bad = (id, p) => { if (problems.length < 10) problems.push(id + ' ' + p); };
    for (const seed of S.MISSIONS) {
      const md = F.buildModel(seed);
      const calls = callsOf(md);
      const key = (st) => JSON.stringify([Object.keys(st.stack.roles).sort().map((r) => r + st.stack.roles[r].label), Math.min(st.tries, 2), st.fix ? st.fix.balls.join('.') + '/' + st.fix.spin : '', st.call ? st.call.balls.join('.') + '/' + st.call.spin : '', st.count, st.done]);
      const seen = new Set();
      const q = [F.start(md)];
      let ends = 0;
      while (q.length) {
        const st = q.shift();
        const k = key(st);
        if (seen.has(k)) continue;
        seen.add(k); scenes++;
        if (st.done) { ends++; continue; }
        if (st.call) {
          const miss = F.outcome(md, st, st.call, [], false); transitions++;
          if (miss.ev.made || miss.st.misses !== st.misses + 1 || !F.sameCall(miss.st.call, st.call)) bad(md.id, '놓침 상태');
          const o = F.outcome(md, st, st.call, madeEvents(md, st.call), false); transitions++;
          if (!o.ev.made || BAD.test(o.ev.text) || o.st.call !== null) bad(md.id, '넣음 상태 ' + o.ev.text);
          q.push(Object.assign({}, o.st, { misses: 0 }));
          continue;
        }
        for (const c of calls) {
          const r = F.confirm(md, st, c, md.balls);
          transitions++;
          const type = r.ev.type;
          if (!['ok', 'wrong1', 'wrong2'].includes(type)) bad(md.id, '모르는 결과 ' + type);
          if (!r.ev.text || BAD.test(r.ev.text) || Array.from(r.ev.text).length > 72) bad(md.id, '문구 ' + r.ev.text);
          if (type === 'ok' && !F.sameCall(r.st.call, c)) bad(md.id, '받은 것이 부른 것과 다름');
          if (type === 'ok' && !(st.fix && F.sameCall(st.fix, c)) && !F.gradeCall(md, st, c).ok) bad(md.id, '틀린 것을 받음');
          if (type === 'ok' && (md.ask === 'set' || md.ask === 'full') && c.balls[0] !== 8 && st.stack.roles[T.ball(md.table, c.balls[0], c.spin).role]) bad(md.id, '이미 있는 자리를 받음');
          if (type === 'ok' && md.ask === 'one' && T.ball(md.table, c.balls[0], c.spin).label !== md.target.label) bad(md.id, '다른 이름표를 받음');
          if (type !== 'ok' && (r.st.call !== null || r.st.clean !== false)) bad(md.id, '틀린 뒤 상태');
          if (type === 'wrong1' && st.tries !== 0) bad(md.id, '두 번째인데 1차');
          if (type === 'wrong2' && (!r.st.fix || !F.gradeCall(md, r.st, r.st.fix).ok)) bad(md.id, '옮겨 둔 것이 바르지 않음');
          q.push(r.st);
        }
      }
      if (!ends) bad(md.id, '끝에 닿지 않음');
    }
    console.log('장면 전수 · 장면 ' + scenes + ' · 전이 ' + transitions + ' · 문제 ' + problems.length + (problems.length ? ' · ' + problems.join(' / ') : ''));
    if (problems.length) process.exitCode = 1;
  }
}

// 정답표 지문(--answers): 42임무의 처음 상태에서 받는 부르기 전부의 지문. 설계서 부록 B와 같은 계산이다.
if (args.includes('--answers')) {
  if (!has('typeof SEEDS === "object" && typeof FLOW === "object"')) console.log('정답표 · SEEDS, FLOW가 아직 없다');
  else {
    const F = has('FLOW'), S = has('SEEDS');
    const all = S.MISSIONS.map((s) => { const md = F.buildModel(s); return [s.id, F.answers(md, F.start(md)).map((c) => c.balls.join('.') + '/' + c.spin)]; });
    const n = all.reduce((a, x) => a + x[1].length, 0);
    console.log('정답표 · 임무 ' + all.length + ' · 받는 부르기 ' + n + ' · 지문 ' + sha(JSON.stringify(all)).slice(0, 12));
  }
}
if (errors.length) { console.log('오류: ' + errors.join(' / ')); process.exitCode = 1; }
