'use strict';
(async () => {
  const out = document.createElement('pre');
  out.id = 'selftest-result';
  out.textContent = 'RUNNING';
  document.body.appendChild(out);
  const results = [];
  const ok = (name, cond, extra) => results.push({ name, pass: !!cond, extra: extra === undefined ? null : extra });
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const waitFor = async (fn, ms = 8000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { try { if (fn()) return true; } catch (e) {} await sleep(30); } return false; };
  const key = (k) => document.body.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));
  const Z = window.CredoZoo;
  const S = Z.state;
  const img = document.getElementById('img-main');
  try {
    await Z.ready;
    const NAME = '__ui_selftest__';
    const inp = document.getElementById('annotator');
    inp.value = NAME;
    inp.dispatchEvent(new Event('change', { bubbles: true }));
    ok('klasyfikujący ustawiony i obraz w kolejce', await waitFor(() => S.annotator === NAME && S.current), S.current && S.current.id);
    ok('przyciski odpowiedzi aktywne', !document.querySelector('#answers-4class .answer').disabled);

    for (const [k, v] of [['w', 'stretch'], ['e', 'log'], ['r', 'neg'], ['q', 'orig']]) {
      key(k);
      ok(`klawisz ${k.toUpperCase()} -> podgląd ${v}`, S.view === v && img.src.includes(`view=${v}`));
    }
    key('v');
    ok('klawisz V cyklicznie -> stretch', S.view === 'stretch');
    key('h');
    ok('klawisz H -> ukryj ramkę', S.hideFrame === true && img.src.includes('hide_frame=1') && document.getElementById('hide-frame').checked);
    key('h');
    ok('obraz zdekodowany', await waitFor(() => img.complete && img.naturalWidth >= 32), img.naturalWidth);
    ok('podgląd powiększony (>= 300 px)', img.getBoundingClientRect().width >= 300, img.getBoundingClientRect().width);
    ok('metadane w rogu', /min\/med\/max/.test(document.getElementById('meta').textContent));

    if (S.task !== '4class') key('b');
    const first = S.current.id;
    key('6');
    ok('tag 6 = ramka UI', S.tags.has('ui_frame'));
    key('1');
    ok('1 -> Dot zapisany', await waitFor(() => S.recent.length && S.recent[0].image_id === first), S.recent[0]);
    ok('tag zapisany razem z decyzją', S.recent[0] && S.recent[0].tags.includes('ui_frame'));
    ok('przejście do kolejnego zdjęcia', S.current && S.current.id !== first);

    const second = S.current.id;
    key('b');
    ok('B -> tryb binarny', S.task === 'binary' && !document.getElementById('answers-binary').hidden);
    key('ArrowRight');
    ok('→ -> sygnał', await waitFor(() => S.recent[0] && S.recent[0].image_id === second && S.recent[0].label === 'signal'));
    const third = S.current.id;
    key('a');
    ok('A -> artefakt', await waitFor(() => S.recent[0] && S.recent[0].image_id === third && S.recent[0].label === 'artefacts'));
    const fourth = S.current.id;
    key(' ');
    ok('Spacja -> niepewny', await waitFor(() => S.recent[0] && S.recent[0].image_id === fourth && S.recent[0].label === 'uncertain'));
    key('b');
    ok('B -> z powrotem 4 klasy', S.task === '4class');

    key('z');
    ok('Z -> cofnięcie przywraca zdjęcie', await waitFor(() => S.current && S.current.id === fourth && S.recent[0].image_id === third));
    ok('lista ostatnich decyzji (<= 5)', document.querySelectorAll('#recent li button').length === 3);

    await Z.refreshStats();
    const st = document.getElementById('stats').textContent;
    ok('panel statystyk pokazuje % artefaktów', /artefaktów/.test(st) && /n = 3/.test(st), st.slice(0, 160));

    const audit = document.getElementById('audit');
    if (!audit.disabled) {
      audit.click();
      ok('audyt -> przycisk predykcji widoczny', await waitFor(() => !document.getElementById('btn-reveal').hidden));
      key('p');
      ok('P -> predykcja odsłonięta', await waitFor(() => !document.getElementById('ai-box').hidden && S.aiRevealed), document.getElementById('ai-box').textContent.slice(0, 120));
      await Z.refreshStats();
      ok('statystyki: porównanie z modelem', await waitFor(() => /Zgodność binarna/.test(document.getElementById('stats').textContent)));
      audit.click();
    } else {
      ok('audyt niedostępny (brak pred_*.csv) - pominięto', true);
    }

    key('?');
    ok('? -> okno pomocy', document.getElementById('dlg-help').open);
    ok('przykłady z hit-images', await waitFor(() => document.querySelectorAll('#examples img').length >= 4), document.querySelectorAll('#examples img').length);
    document.getElementById('dlg-help').close();

    for (let i = 0; i < 6 && S.recent.length; i++) {
      const before = S.recent.length;
      key('z');
      await waitFor(() => S.recent.length < before, 3000);
    }
    ok('sprzątanie: wszystkie decyzje testowe cofnięte', S.recent.length === 0);
  } catch (e) {
    ok('wyjątek', false, String(e && e.stack || e));
  }
  out.textContent = JSON.stringify({ done: true, pass: results.every((r) => r.pass), n: results.length, results }, null, 1);
})();
