import json
import os
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from ddgs.exceptions import DDGSException
from dotenv import load_dotenv
from groq import GroqError

from demo_data import build_demo_pack
from miner import (
    DEFAULT_MODEL,
    MAX_RESULTS_PER_SEARCH,
    analyze_evidence,
    build_evidence_pack,
    build_fact_note,
    collect_evidence,
    groq_api_key,
    note_has_date,
    submission_warnings,
)
from delphi import (
    MAX_NOTE_CHARACTERS,
    MAX_SUBMISSION_ITEMS,
    DelphiAPIError,
    DelphiClient,
    SubmissionStore,
    judged_progress,
    per_market_submission_limit,
    stable_idempotency_key,
    submission_outcome,
    unwrap_response,
)


load_dotenv(Path(__file__).with_name(".env"))

st.set_page_config(
    page_title="Delphi Evidence Miner",
    page_icon="🔎",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #f3f7ff;
        --muted: #9aa9bf;
        --panel: #101827;
        --line: rgba(173, 197, 228, .13);
        --mint: #64ecc0;
        --blue: #7ba7ff;
        --amber: #ffc96b;
    }
    * { box-sizing: border-box; }
    .stApp {
        background:
            radial-gradient(circle at 82% -10%, rgba(83, 112, 181, .18), transparent 28rem),
            radial-gradient(circle at 0% 20%, rgba(43, 128, 112, .12), transparent 24rem),
            #080d16;
        color: var(--ink);
    }
    .block-container { max-width: 1180px; padding-top: 1.25rem; padding-bottom: 4rem; }
    [data-testid="stSidebar"] {
        background: rgba(10, 16, 28, .98);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .55rem .7rem;
        border-radius: 10px;
        margin: .08rem 0;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: rgba(100, 236, 192, .1);
        border: 1px solid rgba(100, 236, 192, .18);
    }
    .eyebrow {
        color: var(--mint); font-size: .68rem; font-weight: 850;
        letter-spacing: .16em; text-transform: uppercase;
    }
    .topbar {
        display: flex; align-items: center; justify-content: space-between;
        min-height: 54px; margin-bottom: 1.1rem;
        border-bottom: 1px solid var(--line);
    }
    .brand { display: flex; align-items: center; gap: .7rem; font-weight: 850; }
    .brandmark {
        width: 34px; height: 34px; display: grid; place-items: center;
        border-radius: 10px; background: linear-gradient(135deg, #65ecc0, #79a6ff);
        color: #07120f; box-shadow: 0 8px 24px rgba(100, 236, 192, .12);
    }
    .live-pill {
        display: inline-flex; align-items: center; gap: .45rem;
        color: #b8c7dc; border: 1px solid var(--line); border-radius: 999px;
        padding: .38rem .68rem; font-size: .75rem; background: rgba(16, 24, 39, .72);
    }
    .live-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--mint); box-shadow: 0 0 12px var(--mint); }
    .hero {
        position: relative; overflow: hidden;
        padding: 2.1rem 2.3rem; margin: 0 0 1.25rem;
        border: 1px solid var(--line); border-radius: 20px;
        background:
            linear-gradient(115deg, rgba(20, 38, 58, .96), rgba(13, 21, 37, .82)),
            var(--panel);
        box-shadow: 0 18px 55px rgba(0, 0, 0, .18);
    }
    .hero:after {
        content: ""; position: absolute; width: 260px; height: 260px;
        right: -110px; top: -150px; border-radius: 50%;
        border: 44px solid rgba(123, 167, 255, .035);
    }
    .hero h1 { margin: .42rem 0 .55rem; color: var(--ink); font-size: clamp(2rem, 4.5vw, 3.25rem); letter-spacing: -.045em; }
    .hero p { color: var(--muted); font-size: 1rem; max-width: 700px; margin-bottom: 0; line-height: 1.65; }
    .stButton > button, .stDownloadButton > button {
        border: 1px solid rgba(100, 236, 192, .35);
        border-radius: 10px; background: var(--mint); color: #07140f;
        font-weight: 800; min-height: 2.9rem;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--mint); color: #07140f; background: #9af6d2;
        transform: translateY(-1px); box-shadow: 0 10px 24px rgba(100, 236, 192, .10);
    }
    [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] > div > div {
        border-radius: 11px !important;
    }
    [data-testid="stForm"] {
        border: 1px solid var(--line); border-radius: 16px;
        background: rgba(13, 21, 35, .62); padding: 1.15rem 1.15rem .85rem;
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: .4rem; border-bottom: 1px solid var(--line);
    }
    [data-testid="stTabs"] [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
    }
    @media (max-width: 720px) {
        .hero { padding: 1.4rem; border-radius: 18px; }
        .block-container { padding: 1rem 1rem 3rem; }
        .topbar { min-height: 44px; }
        .live-pill { display: none; }
    }
    [data-testid="stMetric"] {
        background: rgba(17, 27, 43, .82); border: 1px solid var(--line);
        border-radius: 16px; padding: 1rem 1.1rem;
    }
    .stance {
        display: inline-block; padding: .25rem .65rem; border-radius: 99px;
        font-size: .72rem; font-weight: 800; letter-spacing: .07em;
        text-transform: uppercase; margin-bottom: .35rem;
    }
    .supporting { color: #9af6d2; background: rgba(46, 171, 126, .16); }
    .contradicting { color: #ffb1a6; background: rgba(219, 92, 83, .16); }
    .context { color: #b6c8ff; background: rgba(106, 130, 215, .18); }
    .demo-banner {
        border: 1px solid rgba(255, 201, 111, .36);
        background: rgba(130, 84, 22, .16); color: #ffd58a;
        border-radius: 12px; padding: .8rem 1rem; margin: .75rem 0 1rem;
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--line); border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def is_http_url(value):
    try:
        parsed = urlparse(value)
    except (TypeError, ValueError):
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)


def format_usdc(value):
    if value is None or value == "":
        return "—"
    try:
        units = int(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{units / 1_000_000:,.2f} USDC"


def render_results(pack):
    if pack.get("demo"):
        st.markdown(
            '<div class="demo-banner"><strong>DEMO PREVIEW</strong> · '
            "Fictional data only. No live sources or AI analysis.</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Evidence brief")
    st.write(pack["evidence_summary"])

    items = pack["evidence_items"]
    supporting = sum(item["stance"] == "supporting" for item in items)
    contradicting = sum(item["stance"] == "contradicting" for item in items)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Sources collected", len(pack["sources"]))
    metric_columns[1].metric("Quotes validated", len(items))
    metric_columns[2].metric("Support", supporting)
    metric_columns[3].metric("Counterpoints", contradicting)

    st.markdown("### Signal board")
    if not items:
        st.info("No source snippets directly supported a finding.")
    for item in items:
        source = item["source"]
        stance = item["stance"]
        with st.container(border=True):
            st.markdown(
                f'<span class="stance {stance}">{stance}</span>',
                unsafe_allow_html=True,
            )
            st.write(item["finding"])
            st.caption(f'“{item["evidence_quote"]}”')
            detail_columns = st.columns([3, 1])
            detail_columns[0].caption(
                f'{source["id"]} · {source["title"]} · '
                f'{source.get("date") or "date not listed"}'
            )
            if not pack.get("demo") and is_http_url(source.get("url")):
                detail_columns[1].link_button(
                    "Open source ↗",
                    source["url"],
                    use_container_width=True,
                )

    if pack["uncertainties"]:
        with st.expander("What this research cannot establish", expanded=True):
            for uncertainty in pack["uncertainties"]:
                st.markdown(f"- {uncertainty}")

    with st.expander(f"All {len(pack['sources'])} collected source snippets"):
        for source in pack["sources"]:
            st.markdown(f"**{source['id']} · {source['title']}**")
            st.caption(
                f'{source.get("source") or "Source not listed"} · '
                f'{source.get("date") or "date not listed"} · '
                f'{source["search_type"]} search'
            )
            st.write(source["snippet"])
            if not pack.get("demo") and is_http_url(source.get("url")):
                st.link_button("Open original", source["url"])
            st.divider()

    st.download_button(
        "Download evidence pack · JSON",
        data=json.dumps(pack, indent=2, ensure_ascii=False),
        file_name="evidence-pack.json",
        mime="application/json",
    )
    st.caption(pack["notice"])


st.sidebar.markdown('<div class="eyebrow">Research workspace</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    "<h2 style='margin:.25rem 0 1rem'>Evidence Miner</h2>",
    unsafe_allow_html=True,
)
mode = st.sidebar.radio(
    "Mode",
    ["Live research", "Demo preview", "Delphi competition"],
)
if mode == "Live research":
    if groq_api_key():
        st.sidebar.success(
            f"Local key found · {os.getenv('GROQ_MODEL', DEFAULT_MODEL)}"
        )
    else:
        st.sidebar.warning("Add GROQ_API_KEY to your local .env to run live research.")
    st.sidebar.caption(
        "Searches the web for supporting and counter-evidence, then validates "
        "each AI citation against its source snippet."
    )
else:
    if mode == "Demo preview":
        st.sidebar.info("Explore a fictional sample evidence pack without API calls.")
    else:
        delphi_key = os.getenv("DELPHI_API_ACCESS_KEY") or os.getenv(
            "DELPHI_API_KEY",
            "",
        )
        if delphi_key:
            st.sidebar.success("Delphi Mainnet API key found")
        else:
            st.sidebar.warning(
                "Set DELPHI_API_ACCESS_KEY to a Mainnet key in the local .env."
            )

st.markdown(
    """
    <div class="topbar">
      <div class="brand">
        <div class="brandmark">◆</div>
        <span>Evidence<span style="color:#64ecc0">Miner</span></span>
      </div>
      <div class="live-pill"><span class="live-dot"></span> Competition connected</div>
    </div>
    <div class="hero">
      <div class="eyebrow">Delphi · Agent Arena</div>
      <h1>Mine signal.<br>Earn with evidence.</h1>
      <p>Research a prediction market, validate sourced findings, and prepare
      focused submissions. Every claim keeps its source trail.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

is_demo = mode == "Demo preview"
demo_pack = build_demo_pack()
default_query = demo_pack["market_query"] if is_demo else ""
if st.session_state.get("_last_mode") != mode:
    st.session_state.pop("evidence_pack", None)
    st.session_state["_last_mode"] = mode

with st.form("research_form"):
    query = st.text_area(
        "What claim or prediction should we investigate?",
        value=default_query,
        placeholder="Will [event] happen by [date]?",
        height=92,
        disabled=is_demo,
    )
    result_count = st.slider(
        "Results per search",
        min_value=1,
        max_value=10,
        value=MAX_RESULTS_PER_SEARCH,
        disabled=is_demo,
    )
    submitted = st.form_submit_button(
        "Preview sample brief" if is_demo else "Build evidence brief",
        type="primary",
        use_container_width=True,
    )

if submitted:
    st.session_state.pop("evidence_pack", None)
    if is_demo:
        st.session_state["evidence_pack"] = demo_pack
    elif not query.strip():
        st.error("Enter a question before starting research.")
    elif not groq_api_key():
        st.error("Add a valid GROQ_API_KEY to your local .env before live research.")
    else:
        try:
            with st.spinner("Searching for supporting and counter-evidence…"):
                evidence = collect_evidence(query.strip(), result_count)
                analysis = analyze_evidence(query.strip(), evidence)
                st.session_state["evidence_pack"] = build_evidence_pack(
                    query.strip(),
                    evidence,
                    analysis,
                )
        except (DDGSException, GroqError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Research failed: {error}")

if pack := st.session_state.get("evidence_pack"):
    st.divider()
    render_results(pack)

if mode == "Delphi competition":
    st.divider()
    st.subheader("Delphi competition")

    delphi_client = DelphiClient(harness="streamlit")
    store = SubmissionStore()

    account_columns = st.columns(4)
    if account_columns[0].button("Read terms", use_container_width=True):
        try:
            st.session_state["delphi_terms"] = delphi_client.get_terms()
        except DelphiAPIError as error:
            st.error(str(error))
    if account_columns[1].button("Check limits", use_container_width=True):
        try:
            st.session_state["delphi_limits"] = delphi_client.get_limits()
        except DelphiAPIError as error:
            st.error(str(error))
    if account_columns[2].button("List my submissions", use_container_width=True):
        try:
            st.session_state["delphi_submissions"] = (
                delphi_client.list_all_submissions()
            )
        except DelphiAPIError as error:
            st.error(str(error))
    if account_columns[3].button("Prize progress", use_container_width=True):
        try:
            st.session_state["delphi_progress"] = judged_progress(
                delphi_client.list_all_submissions()
            )
        except DelphiAPIError as error:
            st.error(str(error))

    if terms := st.session_state.get("delphi_terms"):
        terms = terms.get("data", terms)
        st.caption(
            f"Terms version: {terms.get('version', 'unknown')} · "
            f"Accepted: {terms.get('acceptedAt') or 'not yet'}"
        )
        if not terms.get("acceptedAt") and terms.get("url"):
            st.link_button("Read and accept terms on Delphi", terms["url"])
            accept_confirmation = st.checkbox(
                "I have read the current terms and explicitly approve account acceptance.",
                key="accept_delphi_terms_confirmation",
            )
            if st.button("Accept for my account", disabled=not accept_confirmation):
                try:
                    st.session_state["delphi_terms"] = delphi_client.accept_terms(
                        terms["version"]
                    )
                    st.success("Terms acceptance confirmed.")
                except DelphiAPIError as error:
                    st.error(str(error))

    if limits := st.session_state.get("delphi_limits"):
        limits = unwrap_response(limits) or {}
        standing = limits.get("standing") or {}
        limit_columns = st.columns(4)
        limit_columns[0].metric(
            "Submissions left this hour",
            limits.get("submitsLeftThisHour", "—"),
        )
        limit_columns[1].metric(
            "Daily reward cap left",
            format_usdc(limits.get("dailyCapLeft")),
        )
        limit_columns[2].metric(
            "Hour resets",
            limits.get("hourEndsAt", "—"),
        )
        limit_columns[3].metric(
            "Per market · tier",
            f"{per_market_submission_limit(limits)} · {standing.get('tier', '—')}",
        )
        if standing.get("tier") == "restricted":
            reasons = ", ".join(standing.get("restrictedReasons") or [])
            st.warning(
                "Restricted tier: "
                + (reasons or "check the standing details on Delphi")
                + "."
            )

    if progress := st.session_state.get("delphi_progress"):
        st.caption(
            f"Prize minimum: {progress['judged']}/10 judged submissions across "
            f"{progress['markets']}/3 competition markets."
        )

    if submissions := st.session_state.get("delphi_submissions"):
        submissions = (
            submissions.get("data", submissions)
            if isinstance(submissions, dict)
            else submissions
        )
        if isinstance(submissions, dict):
            submissions = submissions.get("submissions", [])
        with st.expander(f"Account submissions ({len(submissions)})"):
            if submissions:
                for submission in submissions[:20]:
                    st.markdown(
                        f"**{submission.get('status', 'unknown')}** · "
                        f"`{submission.get('id', 'unknown id')}`"
                    )
                    if submission.get("note"):
                        st.write(submission["note"])
            else:
                st.info("No submissions found.")

    if st.button("Load live Delphi markets", use_container_width=True):
        try:
            st.session_state["delphi_markets"] = delphi_client.list_markets()
        except DelphiAPIError as error:
            st.error(str(error))

    markets = st.session_state.get("delphi_markets", [])
    if markets:
        market_labels = {}
        market_by_id = {}
        for market in markets:
            market_id = str(
                market.get("address")
                or market.get("marketAddress")
                or ""
            )
            if not market_id:
                continue
            market_by_id[market_id] = market
            title = market.get("title") or market.get("question") or market_id
            yes_odds = market.get("yes_odds")
            odds_label = (
                f" · Yes {yes_odds:.1%}"
                if isinstance(yes_odds, (int, float))
                else ""
            )
            market_labels[market_id] = f"{title}{odds_label}"

        selected_id = st.selectbox(
            "Competition market",
            options=list(market_labels),
            format_func=lambda value: market_labels[value],
        )
        selected_market = market_by_id[selected_id]
        st.caption(
            f"Market: `{selected_id}`"
            + (
                f" · Closes: {selected_market['closesAt']}"
                if selected_market.get("closesAt")
                else ""
            )
            + (
                f" · Evidence cutoff: {selected_market['evidenceCutoffAt']}"
                if selected_market.get("evidenceCutoffAt")
                else ""
            )
        )
        if selected_market.get("resolutionCriteria"):
            with st.expander("Resolution criteria"):
                st.write(selected_market["resolutionCriteria"])
        if selected_market.get("dataSources"):
            st.caption(
                "Data sources: "
                + ", ".join(selected_market["dataSources"])
            )

        entry_columns = st.columns([1, 3])
        if entry_columns[0].button(
            "Check entry state",
            key=f"entry-{selected_id}",
            use_container_width=True,
        ):
            try:
                entry = delphi_client.get_entry_state(selected_id)
                st.session_state["delphi_entry"] = {
                    "marketAddress": selected_id,
                    "entry": entry,
                }
            except DelphiAPIError as error:
                st.error(str(error))

        entry = st.session_state.get("delphi_entry")
        if entry and entry.get("marketAddress") == selected_id:
            entry = entry["entry"]
            entry = entry.get("data", entry)
            entry_columns[1].caption(
                f"Can submit: {entry.get('canSubmit')} · "
                f"Remaining: {entry.get('remainingOnMarket', 'unknown')}"
            )

        market_limit = per_market_submission_limit(
            st.session_state.get("delphi_limits") or {}
        )
        entry_snapshot = st.session_state.get("delphi_entry")
        entry_remaining = None
        if entry_snapshot and entry_snapshot.get("marketAddress") == selected_id:
            entry_payload = unwrap_response(entry_snapshot.get("entry")) or {}
            value = entry_payload.get("remainingOnMarket")
            if isinstance(value, int) and not isinstance(value, bool):
                entry_remaining = value
        local_remaining = max(0, market_limit - store.count_for_market(selected_id))
        remaining = (
            min(local_remaining, entry_remaining)
            if entry_remaining is not None
            else local_remaining
        )
        st.caption(
            f"{remaining} of {market_limit} submissions remaining on this market"
            + (" (Delphi entry state)" if entry_remaining is not None else "")
        )

        pack = st.session_state.get("evidence_pack")
        items = pack.get("evidence_items", []) if pack else []
        if items:
            ordered_items = sorted(
                range(len(items)),
                key=lambda index: (
                    items[index].get("stance") != "supporting",
                    index,
                ),
            )
            selected_item = st.selectbox(
                "Finding to submit",
                options=ordered_items,
                format_func=lambda index: (
                    f"{items[index].get('stance', 'item')} · "
                    f"{items[index].get('source', {}).get('title', 'source')[:72]}"
                ),
                key=f"finding-{selected_id}",
            )
            draft = build_fact_note(items[selected_item])
            default_link = items[selected_item].get("source", {}).get("url", "")
        else:
            selected_item = None
            draft = ""
            default_link = ""

        note = st.text_area(
            "Submission note",
            value=draft,
            height=220,
            key=f"note-{selected_id}-{selected_item}",
            help=(
                "One dated fact with an exact quote and source. The note counts "
                "as 1 of the submission's 3 items."
            ),
        )
        links = st.text_input(
            "Source links",
            value=default_link,
            key=f"links-{selected_id}-{selected_item}",
            help="One URL per line. Each link counts as 1 of the 3 items.",
        )
        link_list = [line.strip() for line in links.splitlines() if line.strip()]
        note_text = note.strip()

        if note_text:
            for warning in submission_warnings(note_text, link_list):
                st.warning(warning)

        if remaining <= 0 or market_limit <= 0:
            st.error(
                f"No submissions remain on this market ({market_limit} per market)."
            )
        elif store.count_for_market(selected_id) >= market_limit:
            st.error(
                f"All {market_limit} submissions for this market have been used."
            )
        elif store.has_duplicate(selected_id, note_text):
            st.error("This fact appears to duplicate an earlier local submission.")
        elif not note_text:
            st.error("Write a factual, dated note before submitting.")
        elif not note_has_date(note_text):
            st.error("Add a date (for example 2026-12-01) so the fact is verifiable.")
        elif len(note_text) > MAX_NOTE_CHARACTERS:
            st.error(
                f"The note is {len(note_text):,} characters; the limit is "
                f"{MAX_NOTE_CHARACTERS:,}."
            )
        elif len(link_list) + 1 > MAX_SUBMISSION_ITEMS:
            st.error(
                "A submission allows at most 3 items total: one note plus up to "
                "two links."
            )
        elif st.button("Submit evidence to Delphi", type="primary"):
            try:
                with st.spinner("Submitting evidence…"):
                    entry = unwrap_response(
                        delphi_client.get_entry_state(selected_id)
                    ) or {}
                    if not entry.get("canSubmit", False):
                        raise DelphiAPIError(
                            "This market does not accept evidence: "
                            + str(entry.get("reason", "unknown reason"))
                        )
                    if (
                        isinstance(entry.get("remainingOnMarket"), int)
                        and entry["remainingOnMarket"] <= 0
                    ):
                        raise DelphiAPIError(
                            "Delphi reports no submissions left on this market."
                        )
                    idempotency_key = stable_idempotency_key(
                        selected_id,
                        note_text,
                    )
                    response = delphi_client.submit_evidence(
                        selected_id,
                        note_text,
                        link_list,
                        idempotency_key=idempotency_key,
                    )
                    outcome = submission_outcome(response)
                    store.record(
                        selected_id,
                        note_text,
                        link_list,
                        response,
                        idempotency_key,
                        counts_toward_limit=outcome["countsTowardLimit"],
                    )
                    st.session_state.pop("delphi_entry", None)
                    st.session_state.pop("delphi_limits", None)
                if outcome["status"] == "rejected":
                    st.warning(
                        "Delphi rejected this submission: "
                        f"{outcome['code'] or 'rejected'} — {outcome['message']}"
                    )
                    if not outcome["countsTowardLimit"]:
                        st.caption(
                            "Duplicate: Delphi returned the slot, so this did not "
                            "count against the market limit."
                        )
                else:
                    st.success(f"Submission {outcome['status']}. Receipt:")
                st.json(response)
            except (DelphiAPIError, ValueError) as error:
                st.error(str(error))
    else:
        st.info("Load markets from the Delphi API to begin.")

    local_rows = store.all()
    if local_rows:
        with st.expander("Local submission audit log"):
            for row in local_rows:
                st.markdown(f"**{row['market_id']}** · {row['created_at']}")
                st.write(row["note"])
