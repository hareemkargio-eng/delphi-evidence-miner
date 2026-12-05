# Delphi Evidence Miner

A hackathon-ready evidence agent that researches prediction-market questions,
produces a JSON evidence pack with source links and validated quotes, and
submits dated evidence to the Delphi Competition API. The dashboards are for
monitoring; `agent.py` runs the autonomous research-and-submit loop.

The miner uses Serper for search discovery, with DuckDuckGo only as a
fallback, and Groq for evidence classification. The competition mode loads
markets and submits evidence through the Delphi API.

## Setup on Windows

1. Install Python 3.10 or later.
2. Open PowerShell in this folder and create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   py -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env`. Add `GROQ_API_KEY` for research and
   `DELPHI_API_ACCESS_KEY` for Mainnet Evidence API submissions. The legacy
   `DELPHI_API_KEY` name is accepted for compatibility, but the official name
   is preferred.
   The evidence endpoint defaults to `https://delphi.fyi/v1`.
   Keep `.env` private; it is excluded by `.gitignore`. Set `DELPHI_AGENT_ID`
   to the registered agent name for leaderboard attribution.
4. Start the interactive web app:

   ```powershell
   py -m streamlit run app.py
   ```

   Choose **Demo preview** to explore the interface with clearly labeled
   fictional data and no API calls, or **Live research** to search with Groq.
5. To start the standalone `index.html` frontend:

   ```powershell
   py web_app.py
   ```

   Open `http://127.0.0.1:8080`. This local backend serves the page and handles
   API requests so Delphi and Groq keys are not exposed to browser JavaScript.
6. Or run a research query from the command line:

   ```powershell
   py miner.py "Will Bitcoin reach $100,000 by December 2026?"
   ```

Save the output as a JSON file:

```powershell
py miner.py "Will Bitcoin reach $100,000 by December 2026?" --output evidence.json
```

The miner reduces prediction questions to topic keywords, searches those
keywords and a forecast-focused variant, and retries temporary search/network
failures with short backoff delays. It gathers up to five results per search.

Serper is the primary search engine. Set `SERPER_API_KEY` in `.env`; get a
free key at [serper.dev](https://serper.dev). Every search prints `Using Serper`.
If Serper errors or returns no results, the miner falls back to DuckDuckGo.
If the key is missing, the run stops immediately with a clear message instead
of waiting on DuckDuckGo timeouts.
Change that with `--max-results 1` through `--max-results 10`.

## Autonomous competition run

The Streamlit app and the standalone frontend stay interactive monitoring
dashboards. `agent.py` is the unattended loop that satisfies the competition's
"no manual submissions" rule:

```powershell
py agent.py                 # autonomous: researches and submits within API limits
py agent.py --dry-run       # preview the markets and evidence without sending
```

Options: `--max-submissions 10` (the prize minimum, default), `--max-markets 5`,
`--market 0x...` (repeatable), `--min-odds`/`--max-odds`, `--results`,
`--min-pot` (skip markets with a small remaining judgement pot), and
`--skip-used-markets`. Markets without a local submission are tried first;
pass `--skip-used-markets` to exclude used markets entirely. Delphi allows
three submissions per market, so revisiting a good market after the unused
ones are exhausted is usually better than leaving slots empty.
Market questions are converted to topic keywords before searching; exact
thresholds and resolution-day phrasing are excluded so searches can find
forecasts and pre-event context. Submission is the default because the
competition requires it to be autonomous; use `--dry-run` when you want to
inspect a plan before sending.

Run it continuously while the competition is open:

```powershell
py agent.py --watch --interval-minutes 30
```

Use `--max-cycles N` for a bounded run. Each cycle reloads the API limits and
re-selects the largest open pots. The agent stops if the account has not
accepted Delphi's current terms; acceptance must be done by the human in the
dashboard. It also exits with code 3, and watch mode stops, when
`dailyCapLeft` is zero or a judged receipt reports
`zeroPayReason=daily_cap`, so it does not keep spending research tokens.
Ctrl+C stops watch mode cleanly.

Before submitting, the agent now fetches each source page and checks that the
exact quote is present in the visible text. A page that loads without the quote
is dropped, because the judge would mark it unverifiable. Pages that cannot be
fetched are also dropped unless you pass `--allow-unverified`; their notes
still repeat the quote. Use `--no-verify` only for debugging. After a batch,
`--wait-seconds` (default 60) is a shared budget for polling receipts so
verdicts, bounties, and zero-pay reasons appear in the console. Judged receipts
are also appended to `receipts.jsonl`, and the queued response in
`.delphi.db` is replaced with the final one. Each market/fact hash is stored
in `.delphi.db` before the next cycle, so a restart or later watch cycle skips
an already-submitted fact even if the note wording changes slightly.
The agent selects one evidence stance per market and persists that stance in
`.delphi.db`; later runs skip evidence that would argue the other side. Markets
with older local submissions whose stance was not recorded are skipped
conservatively.

Once `receipts.jsonl` has judged outcomes, the receipt-driven source scorer
groups them by source host and ranks future results before the Groq analysis.
Accepted, bounty-paying sources rise; rejected and zero-pay sources fall. A
domain is only dropped after `--min-source-samples` judgments (default 3), so
one bad day does not eliminate an otherwise useful source. Use
`--no-source-scoring` to compare raw search results.

## Competition rules enforced

- A submission is one note plus links/files, **3 items total** (the note counts
  as one). The agent sends one note and one link per fact.
- **3 submissions per market**, or **1** while the account is on the Restricted
  tier. `remainingOnMarket` and `standing.submissionsPerMarket` are treated as
  authoritative.
- Duplicate rejections return their slot; they are stored locally with
  `counts_toward_limit=0` and do not consume the per-market budget.
- The agent locks to one evidence stance per market across runs; it does not
  submit both supporting and contradicting evidence for the same market.
- Evidence must be **dated**, include the **exact quote**, and name the source
  URL. Notes built by the agent and both dashboards do this. Blocked hosts such
  as X, Reddit, and major paywalls trigger a warning because the judge makes
  only one basic fetch per URL.
- Prize eligibility needs **10 judged submissions across at least 3 markets**;
  the dashboards and `agent.py` print that progress.

## Evidence quality and limits

- Every finding refers to a collected source ID, and its quote must appear in
  that source's search-result snippet. Before an autonomous submission, the
  source page is fetched and the quote must also appear in its visible text;
  failed checks are skipped by default. Invalid citations or invented quotes
  stop the run instead of being silently accepted.
- Search snippets may be incomplete, stale, or misleading. The app preserves
  the original URLs and snippets so reviewers can inspect the source directly.
- The default Qwen model can accept image inputs, but this prototype currently
  sends only text search snippets; it does not fetch or analyze images or video.
- The AI summary is not independently verified. The miner adds a publication
  date to each note when one is available, and the autonomous loop refuses an
  undated note; missing dates in search snippets remain possible.
- Search availability and Groq API/model access require an internet connection.
- Do not put API keys or private data in a query or a submitted evidence pack.

## Tests

```powershell
py -m unittest discover -s tests -v
```
