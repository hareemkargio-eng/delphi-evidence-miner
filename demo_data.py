from datetime import datetime, timezone


def build_demo_pack():
    query = "Will fictional ExampleTech launch on schedule?"
    sources = [
        {
            "id": "S1",
            "search_type": "primary",
            "title": "Illustrative launch roadmap",
            "url": "https://example.com/demo/launch-roadmap",
            "snippet": (
                "The fictional ExampleTech roadmap targets a Q3 launch, "
                "conditional on completing final QA."
            ),
            "date": "2026-07-08",
            "source": "Demo dataset",
        },
        {
            "id": "S2",
            "search_type": "counter",
            "title": "Illustrative readiness update",
            "url": "https://example.com/demo/readiness-update",
            "snippet": (
                "The fictional project status update says two release-blocking "
                "tests remain unresolved."
            ),
            "date": "2026-07-15",
            "source": "Demo dataset",
        },
        {
            "id": "S3",
            "search_type": "primary",
            "title": "Illustrative partner briefing",
            "url": "https://example.com/demo/partner-briefing",
            "snippet": (
                "The fictional partner briefing says pilot onboarding is "
                "already underway."
            ),
            "date": "2026-07-22",
            "source": "Demo dataset",
        },
    ]
    evidence_items = [
        {
            "source_id": "S1",
            "stance": "supporting",
            "finding": "A target launch is planned, but it depends on final QA.",
            "evidence_quote": (
                "The fictional ExampleTech roadmap targets a Q3 launch"
            ),
        },
        {
            "source_id": "S2",
            "stance": "contradicting",
            "finding": "Unresolved release-blocking tests could delay launch.",
            "evidence_quote": (
                "two release-blocking tests remain unresolved."
            ),
        },
        {
            "source_id": "S3",
            "stance": "context",
            "finding": "Pilot onboarding suggests preparation is underway.",
            "evidence_quote": "pilot onboarding is already underway.",
        },
    ]
    source_by_id = {source["id"]: source for source in sources}
    return {
        "market_query": query,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "Demo preview",
        "evidence_summary": (
            "The sample signals are mixed: a launch target and pilot onboarding "
            "are offset by unresolved release-blocking tests."
        ),
        "evidence_items": [
            {**item, "source": source_by_id[item["source_id"]]}
            for item in evidence_items
        ],
        "uncertainties": [
            "All sources and quotes are fictional preview data.",
            "This preview makes no live search or AI request.",
        ],
        "sources": sources,
        "notice": (
            "Demo preview only — fictional sources, no live search or AI "
            "analysis. Do not use as real-world evidence."
        ),
        "demo": True,
    }
