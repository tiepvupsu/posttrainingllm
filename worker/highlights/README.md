# Shared highlights Worker

Readers' highlights are always saved in their own browser. This Worker adds the shared part: each
highlight is also sent anonymously here, and every page asks for the passages that at least two
readers highlighted (`highlights_min` in `_config.yml`), which it underlines: dotted for 2 readers,
dashed for 3 to 4, solid for 5 or more.

What is stored per highlight: the page path, the passage's text and 32 characters around it, its
position, the day, and a random id made in the reader's browser (to count each reader once). No IP
address, cookie, name or user agent. Passages that only one reader chose are never sent back out.

It runs on Cloudflare's free plan (Workers: 100,000 requests a day; D1: 5 GB, 5 million row reads
a day), so it costs nothing at this site's size.

## Deploy (once, about 10 minutes)

You need Node.js 22 or newer (`node -v`).

1. Make a free Cloudflare account at https://dash.cloudflare.com/sign-up (no card needed).
2. In this folder, sign in from the terminal; a browser tab asks you to allow Wrangler:

   ```bash
   cd worker/highlights
   npx wrangler@4 login
   ```

3. Create the database and paste the `database_id` it prints into `wrangler.toml`:

   ```bash
   npx wrangler@4 d1 create posttrainingllm-highlights
   ```

4. Create the table:

   ```bash
   npx wrangler@4 d1 execute posttrainingllm-highlights --remote --file schema.sql
   ```

5. Deploy. It prints the address, like `https://posttrainingllm-highlights.<your-name>.workers.dev`:

   ```bash
   npx wrangler@4 deploy
   ```

6. Put that address in `_config.yml` as `highlights_api: "https://posttrainingllm-highlights.<your-name>.workers.dev"`
   and publish the site. Shared highlights then work on the published pages.

To try the deployed Worker on a local preview before publishing, open any page with
`?hlapi=<the address>`, for example `http://localhost:4005/posttrainingllm/sft?hlapi=https://...workers.dev`.

## Run it locally

```bash
npx wrangler@4 d1 execute posttrainingllm-highlights --local --file schema.sql
npx wrangler@4 dev --port 8787
```

and open `http://localhost:4005/posttrainingllm/sft?hlapi=http://localhost:8787`.

## Look at or clean the data

```bash
npx wrangler@4 d1 execute posttrainingllm-highlights --remote --command "SELECT page, COUNT(DISTINCT uid) AS readers, COUNT(*) AS highlights FROM hl GROUP BY page"
npx wrangler@4 d1 execute posttrainingllm-highlights --remote --command "DELETE FROM hl WHERE page = '/posttrainingllm/old-page'"
```

## Limits against abuse

At most 30 writes a minute from one address (counted by Cloudflare, not stored), 300 highlights a
day and 200 per page for one browser id, 1000 characters per highlight, and only pages under
`/posttrainingllm/` from the site's own address. A page only draws text it already contains, so
nothing sent to the Worker can add words to the site; the worst a spammer can do is underline
real passages, which the DELETE above undoes.
