/* Shared reader highlights: a Cloudflare Worker with a D1 database.

   POST /add   {page, u, s, e, q, p, x}  save one reader's highlight
   POST /del   {page, u, s, e}           remove it
   GET  /page?p=<page>                   passages that at least two readers chose

   Stored per row: the page path, a random browser id (u), the passage's text, 32 characters of
   context on each side, its position, and the day. No IP address, cookie or user agent is kept.
   GET returns only highlights that overlap another reader's, grouped by passage, without ids, so a
   passage only one reader chose never leaves the database. The page draws only text it already
   contains, so nothing sent here can add text to the site. */

const MAX_Q = 1000, PER_DAY = 300, PER_PAGE = 200, MAX_ROWS = 5000, TTL = 300;
const cache = new Map(); // page -> {at, body}: in-memory, per Worker instance, for TTL seconds

export default {
  async fetch(req, env) {
    const url = new URL(req.url), origin = req.headers.get("Origin") || "";
    const allowed = env.ORIGINS.split(/\s+/).includes(origin);
    const cors = { "Access-Control-Allow-Origin": allowed ? origin : "https://machinelearningcoban.com", Vary: "Origin" };
    const reply = (body, status = 200, extra = {}) =>
      new Response(typeof body === "string" ? body : JSON.stringify(body),
                   { status, headers: { "Content-Type": "application/json", ...cors, ...extra } });

    if (req.method === "OPTIONS") return new Response(null, { headers: { ...cors, "Access-Control-Allow-Methods": "GET, POST" } });

    if (req.method === "GET" && url.pathname === "/page") {
      const page = url.searchParams.get("p") || "";
      if (!validPage(page, env)) return reply({ error: "page" }, 400);
      const hit = cache.get(page);
      if (hit && Date.now() - hit.at < TTL * 1000) return reply(hit.body, 200, { "Cache-Control": `public, max-age=${TTL}` });
      const { results } = await env.DB.prepare("SELECT uid, s, e, q, p, x FROM hl WHERE page = ? LIMIT ?")
        .bind(page, MAX_ROWS).all();
      const body = JSON.stringify({ spans: popular(results) });
      cache.set(page, { at: Date.now(), body });
      return reply(body, 200, { "Cache-Control": `public, max-age=${TTL}` });
    }

    if (req.method === "POST" && (url.pathname === "/add" || url.pathname === "/del")) {
      if (!allowed) return reply({ error: "origin" }, 403);
      if (env.LIMIT) {
        const { success } = await env.LIMIT.limit({ key: req.headers.get("CF-Connecting-IP") || "?" });
        if (!success) return reply({ error: "slow down" }, 429);
      }
      let b;
      try { b = JSON.parse(await req.text()); } catch { return reply({ error: "json" }, 400); }
      const s = b.s, e = b.e;
      if (!validPage(b.page, env) || !/^[0-9a-f]{32}$/.test(b.u || "") || !Number.isInteger(s) || !Number.isInteger(e) ||
          s < 0 || e <= s || e > 1e6) return reply({ error: "fields" }, 400);
      if (url.pathname === "/del") {
        await env.DB.prepare("DELETE FROM hl WHERE page = ? AND uid = ? AND s = ? AND e = ?").bind(b.page, b.u, s, e).run();
        return reply({ ok: true });
      }
      const q = str(b.q, MAX_Q), p = str(b.p, 64), x = str(b.x, 64);
      if (q === null || p === null || x === null || q.length < 2) return reply({ error: "fields" }, 400);
      const day = Math.floor(Date.now() / 864e5);
      const [today, onPage] = await env.DB.batch([
        env.DB.prepare("SELECT COUNT(*) AS n FROM hl WHERE uid = ? AND day = ?").bind(b.u, day),
        env.DB.prepare("SELECT COUNT(*) AS n FROM hl WHERE uid = ? AND page = ?").bind(b.u, b.page),
      ]);
      if (today.results[0].n >= PER_DAY || onPage.results[0].n >= PER_PAGE) return reply({ error: "limit" }, 429);
      await env.DB.prepare("INSERT OR REPLACE INTO hl (page, uid, s, e, q, p, x, day) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
        .bind(b.page, b.u, s, e, q, p, x, day).run();
      return reply({ ok: true });
    }
    return reply({ error: "not found" }, 404);
  },
};

function validPage(page, env) {
  return typeof page === "string" && page.length < 200 && page.startsWith(env.PATH_PREFIX) && /^[a-z0-9/_-]*$/.test(page);
}
function str(v, max) { return typeof v === "string" && v.length <= max ? v : null; }

/* Keep each row whose span overlaps a span of a different reader; group equal spans with a count. */
function popular(rows) {
  const n = rows.reduce((m, r) => Math.max(m, r.e), 0) + 1, diff = new Int32Array(n + 1);
  const byUid = new Map();
  for (const r of rows) (byUid.get(r.uid) || byUid.set(r.uid, []).get(r.uid)).push(r);
  /* Count each reader at most once per character, even if their own spans overlap. */
  for (const list of byUid.values()) {
    list.sort((a, b) => a.s - b.s);
    let cs = -1, ce = -1;
    for (const r of list) {
      if (r.s > ce) { if (ce > cs) diff[cs]++, diff[ce]--; cs = r.s; ce = r.e; } else ce = Math.max(ce, r.e);
    }
    if (ce > cs) diff[cs]++, diff[ce]--;
  }
  const hot = new Int32Array(n + 1); // hot[i] = number of characters before i covered by 2+ readers
  for (let i = 0, c = 0; i < n; i++) { c += diff[i]; hot[i + 1] = hot[i] + (c >= 2 ? 1 : 0); }
  const groups = new Map();
  for (const r of rows) {
    if (hot[r.e] - hot[r.s] === 0) continue;
    const k = r.s + ":" + r.e + ":" + r.q, g = groups.get(k);
    if (g) g.n++; else groups.set(k, { s: r.s, e: r.e, q: r.q, p: r.p, x: r.x, n: 1 });
  }
  return [...groups.values()];
}
