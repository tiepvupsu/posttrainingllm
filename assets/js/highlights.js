/* Reader highlights. Select text in a section, press "Highlight": the passage is saved in this
   browser (localStorage) and drawn again on the next visit. Nothing leaves the browser unless the
   site sets highlights_api (see _includes/highlights.html): then highlights are also sent,
   anonymously, to a small Cloudflare Worker (worker/highlights), and passages that several readers
   highlighted are underlined for everyone, more strongly the more readers chose them.

   A highlight is stored as its text (q), the 32 characters before (p) and after (x) it, and its
   position (s, e) in the page's text, where each equation counts as its TeX source. If the page is
   edited, the passage is found again by its text and context; if it is gone, nothing is drawn and
   the highlight stays saved in case the text comes back. */
(function () {
  var cfg = Object.assign({ api: window.ptlHlApi || "" }, document.currentScript.dataset), art = document.querySelector("article");
  if (!art || !window.getSelection) return;
  var page = location.pathname.replace(/\.html$/, "").replace(/\/index$/, "/");
  var KEY = "ptl-hl:" + page, MATH = ".katex, mjx-container", CTX = 32;
  var BLOCK = /^(P|LI|DIV|H[1-6]|TD|TH|FIGCAPTION|FIGURE|PRE|BLOCKQUOTE|TR|DT|DD|UL|OL|TABLE|DETAILS|SUMMARY)$/;

  function load() { try { return JSON.parse(localStorage.getItem(KEY)) || []; } catch (e) { return []; } }
  function save(list) { try { localStorage.setItem(KEY, JSON.stringify(list)); } catch (e) {} }

  /* ---- the page as one string: text with whitespace collapsed, each equation as $TeX$ ---- */
  var jaxTex = null;
  function tex(el) {
    var a = el.querySelector('annotation[encoding="application/x-tex"]');
    if (a) return a.textContent;
    if (!jaxTex && window.MathJax && MathJax.startup && MathJax.startup.document) {
      jaxTex = new Map();
      MathJax.startup.document.getMathItemsWithin(art).forEach(function (m) { jaxTex.set(m.typesetRoot, m.math); });
    }
    return (jaxTex && jaxTex.get(el)) || el.textContent;
  }
  function index() {
    var segs = [], text = "", sp = true;
    (function walk(n) {
      for (var c = n.firstChild; c; c = c.nextSibling) {
        if (c.nodeType === 3) {
          var v = c.nodeValue, map = [], s = text.length;
          for (var i = 0; i < v.length; i++) {
            if (/\s/.test(v[i])) { if (!sp) { text += " "; map.push(i); sp = true; } }
            else { text += v[i]; map.push(i); sp = false; }
          }
          segs.push({ n: c, s: s, e: text.length, map: map });
        } else if (c.nodeType === 1) {
          if (c.matches(MATH)) {
            var s2 = text.length; text += "$" + tex(c).replace(/\s+/g, " ").trim() + "$"; sp = false;
            segs.push({ n: c, s: s2, e: text.length, math: true });
          } else if (!c.matches("script, style, .hl-skip")) {
            var b = BLOCK.test(c.tagName);
            if (b && !sp) { text += " "; sp = true; }
            walk(c);
            if (b && !sp) { text += " "; sp = true; }
          }
        }
      }
    })(art);
    return { segs: segs, text: text };
  }
  /* A selection boundary (node, offset) as a position in the string. */
  function pos(ix, node, off, isEnd) {
    for (var i = 0; i < ix.segs.length; i++) {
      var g = ix.segs[i];
      if (g.math && g.n.contains(node)) return isEnd ? g.e : g.s;
      if (g.n === node) {
        for (var k = 0; k < g.map.length; k++) if (g.map[k] >= off) return g.s + k;
        return g.e;
      }
    }
    var r = document.createRange(); r.setStart(node, off);
    for (i = 0; i < ix.segs.length; i++) if (r.comparePoint(ix.segs[i].n, 0) >= 0) return ix.segs[i].s;
    return ix.text.length;
  }

  /* ---- find a saved passage again ---- */
  function common(a, b, fromEnd) {
    var n = 0, m = Math.min(a.length, b.length);
    while (n < m && (fromEnd ? a[a.length - 1 - n] === b[b.length - 1 - n] : a[n] === b[n])) n++;
    return n;
  }
  function resolve(h, text) {
    if (text.slice(h.s, h.e) === h.q) return [h.s, h.e];
    var best = null, bestScore = -1, i = text.indexOf(h.q);
    while (i >= 0) {
      var score = common(text.slice(Math.max(0, i - CTX), i), h.p, true) +
                  common(text.slice(i + h.q.length, i + h.q.length + CTX), h.x, false) - Math.abs(i - h.s) / 1e4;
      if (score > bestScore) { bestScore = score; best = [i, i + h.q.length]; }
      i = text.indexOf(h.q, i + 1);
    }
    if (best) return best;
    /* The passage itself was edited: take what now sits between its unchanged context. */
    if (h.p.length >= 16 && h.x.length >= 16) {
      var a = text.indexOf(h.p), z = a >= 0 ? text.indexOf(h.x, a + h.p.length) : -1;
      if (a >= 0 && z >= 0) {
        var s = a + h.p.length, len = z - s;
        if (len > 0 && len < 2 * h.q.length + 20 && len > h.q.length / 2) return [s, z];
      }
    }
    return null;
  }

  /* ---- drawing ---- */
  function draw(s, e, cls, attrs) {
    var ix = index(), els = [];
    ix.segs.forEach(function (g) {
      if (g.e <= s || g.s >= e) return;
      if (g.math) { g.n.classList.add(cls + "-math"); els.push(g.n); return; }
      var a = g.map[Math.max(s, g.s) - g.s], b = g.map[Math.min(e, g.e) - g.s - 1] + 1, n = g.n;
      if (!n.nodeValue.slice(a, b).trim() && !/^inline/.test(getComputedStyle(n.parentNode).display)) return;
      var m = document.createElement("mark"), r = document.createRange();
      m.className = cls; r.setStart(n, a); r.setEnd(n, b); r.surroundContents(m); els.push(m);
    });
    els.forEach(function (el) { for (var k in attrs) el.setAttribute(k, attrs[k]); });
  }
  /* Remove own highlights: unwrap their marks, clear their equations. */
  function undraw() {
    art.querySelectorAll("mark.hl").forEach(function (el) {
      var p = el.parentNode; while (el.firstChild) p.insertBefore(el.firstChild, el);
      p.removeChild(el); p.normalize();
    });
    art.querySelectorAll(".hl-math").forEach(function (el) { el.classList.remove("hl-math"); el.removeAttribute("data-hl"); });
  }

  /* ---- own highlights ---- */
  var mine = [];
  function redraw() {
    undraw();
    var text = index().text;
    mine.forEach(function (h) {
      var r = resolve(h, text);
      if (r) draw(r[0], r[1], "hl", { "data-hl": h.id });
    });
  }
  function add(range) {
    var ix = index(), s = pos(ix, range.startContainer, range.startOffset, false),
        e = pos(ix, range.endContainer, range.endOffset, true), t = ix.text;
    while (s < e && t[s] === " ") s++;
    while (e > s && t[e - 1] === " ") e--;
    if (e - s < 2) return;
    /* Overlapping highlights merge into one. */
    var keep = [];
    mine.forEach(function (h) {
      var r = resolve(h, t);
      if (r && r[0] <= e && r[1] >= s) { s = Math.min(s, r[0]); e = Math.max(e, r[1]); share("del", h); }
      else keep.push(h);
    });
    var h = { id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
              s: s, e: e, q: t.slice(s, e), p: t.slice(Math.max(0, s - CTX), s), x: t.slice(e, e + CTX) };
    mine = keep.concat([h]); save(mine); share("add", h); redraw();
  }
  function remove(id) {
    mine = mine.filter(function (h) { if (h.id === id) share("del", h); return h.id !== id; });
    save(mine); redraw();
  }

  /* ---- shared highlights (only when the site sets highlights_api) ---- */
  function uid() {
    var u = localStorage.getItem("ptl-hl-uid");
    if (!u) {
      u = Array.from(crypto.getRandomValues(new Uint8Array(16)), function (b) { return (b + 256).toString(16).slice(1); }).join("");
      localStorage.setItem("ptl-hl-uid", u);
    }
    return u;
  }
  function share(op, h) {
    if (!cfg.api || h.q.length > 1000) return;
    try {
      /* text/plain keeps this a simple request (no CORS preflight); the Worker parses the JSON. */
      fetch(cfg.api + "/" + op, { method: "POST", keepalive: true, headers: { "Content-Type": "text/plain" },
        body: JSON.stringify({ page: page, u: uid(), s: h.s, e: h.e, q: h.q, p: h.p, x: h.x }) }).catch(function () {});
    } catch (e) {}
  }
  function popular() {
    if (!cfg.api) return;
    fetch(cfg.api + "/page?p=" + encodeURIComponent(page)).then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) {
        if (!d || !d.spans || !d.spans.length) return;
        var text = index().text, cover = new Uint16Array(text.length + 1), min = +cfg.min || 2;
        d.spans.forEach(function (h) {
          var r = resolve(h, text); if (!r) return;
          for (var i = r[0]; i < r[1]; i++) cover[i] += h.n;
        });
        /* Each run of text that at least `min` readers chose is underlined; level 1-3 by count. */
        var runs = [];
        for (var i = 0; i < text.length;) {
          if (cover[i] < min) { i++; continue; }
          var j = i, top = 0; while (j < text.length && cover[j] >= min) top = Math.max(top, cover[j++]);
          while (text[i] === " ") i++;
          var k = j; while (k > i && text[k - 1] === " ") k--;
          if (k > i) runs.push([i, k, top]);
          i = j;
        }
        runs.forEach(function (r) {
          draw(r[0], r[1], "hlp", { "data-lvl": r[2] >= 5 ? 3 : r[2] >= 3 ? 2 : 1,
                             title: (cfg.readers || "Highlighted by {n} readers").replace("{n}", r[2]) });
        });
      }).catch(function () {});
  }

  /* ---- the button ---- */
  var btn = document.createElement("button"), target = null;
  btn.type = "button"; btn.className = "hl-btn hl-skip"; btn.hidden = true;
  document.body.appendChild(btn);
  function place(rect, label, t) {
    target = t; btn.textContent = label; btn.hidden = false;
    var w = btn.offsetWidth, x = rect.left + rect.width / 2 - w / 2;
    btn.style.left = Math.max(8, Math.min(x, document.documentElement.clientWidth - w - 8)) + window.scrollX + "px";
    btn.style.top = rect.bottom + 8 + window.scrollY + "px";
  }
  function check() {
    var sel = getSelection();
    if (!sel.rangeCount || sel.isCollapsed) { if (target && target.range) btn.hidden = true; return; }
    var r = sel.getRangeAt(0);
    if (!art.contains(r.commonAncestorContainer) || !sel.toString().trim()) { btn.hidden = true; return; }
    var rects = r.getClientRects(), last = rects[rects.length - 1] || r.getBoundingClientRect();
    place(last, cfg.label || "Highlight", { range: r.cloneRange() });
  }
  document.addEventListener("mouseup", function () { setTimeout(check, 10); });
  document.addEventListener("keyup", function (e) { if (e.shiftKey) check(); });
  document.addEventListener("selectionchange", function () {
    if (!btn.hidden && target && target.range) clearTimeout(window.ptlHlT), window.ptlHlT = setTimeout(check, 250);
  });
  document.addEventListener("touchend", function () { setTimeout(check, 300); });
  btn.addEventListener("mousedown", function (e) { e.preventDefault(); });
  btn.addEventListener("click", function () {
    if (!target) return;
    if (target.range) { add(target.range); getSelection().removeAllRanges(); }
    else remove(target.id);
    btn.hidden = true; target = null;
  });
  art.addEventListener("click", function (e) {
    var m = e.target.closest && e.target.closest("[data-hl]");
    if (!m || !getSelection().isCollapsed) return;
    var line = [].find.call(m.getClientRects(), function (r) { return r.top <= e.clientY && e.clientY <= r.bottom; }) || m.getBoundingClientRect();
    place({ left: e.clientX, width: 0, bottom: line.bottom }, cfg.remove || "Remove highlight", { id: m.getAttribute("data-hl") });
  });
  document.addEventListener("mousedown", function (e) { if (e.target !== btn && !(target && target.id && e.target.closest("[data-hl]"))) btn.hidden = true; });

  function start() {
    if (start.done) return; start.done = true;
    mine = load(); redraw(); popular();
  }
  /* Draw once the equations are typeset, so their text is known (or after 5 s if math fails to load). */
  if (window.ptlMathReady) start();
  else { document.addEventListener("ptl:math", start); setTimeout(start, 5000); }
})();
