"""Rank evidence sources using past Delphi receipts.

The scorer reads receipts.jsonl, groups outcomes by source host, and returns
domains that have repeatedly paid above those that keep producing rejected or
zero-pay submissions. Unknown domains stay neutral, and a domain is only
dropped after a minimum number of judgments.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

FINAL_STATUSES = {"judged", "rejected", "failed", "unmatched"}
ACCEPTED_VERDICTS = {"accepted", "approved"}
DEFAULT_RECEIPT_LOG = Path(__file__).with_name("receipts.jsonl")


def source_host(url):
    """Return a normalized host for a source URL, or an empty string."""
    try:
        host = urlparse(str(url or "")).hostname or ""
    except ValueError:
        return ""
    return host.casefold().removeprefix("www.")


@dataclass
class DomainStats:
    host: str
    judgments: int = 0
    accepted: int = 0
    rejected: int = 0
    zero_pay: int = 0
    bounties: int = 0

    @property
    def score(self):
        """Smoothed score; positive domains paid, negative ones did not."""
        positive = self.accepted + 0.5 * self.bounties
        negative = (self.judgments - self.accepted) + 1.5 * self.zero_pay
        return (positive - negative) / (self.judgments + 2)


class SourceScorer:
    """Aggregate receipt outcomes and rank or filter future search results."""

    def __init__(
        self,
        path=None,
        min_samples=3,
        drop_score=-0.35,
        keep_minimum=3,
    ):
        self.path = Path(path or DEFAULT_RECEIPT_LOG)
        self.min_samples = max(1, int(min_samples))
        self.drop_score = float(drop_score)
        self.keep_minimum = max(1, int(keep_minimum))
        self.stats = self._aggregate(self._latest_records())

    def _latest_records(self):
        records = {}
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                record = json.loads(line)
            except (TypeError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            submission_id = str(record.get("submission_id") or "")
            if submission_id:
                records[submission_id] = record
        return list(records.values())

    def _aggregate(self, records):
        stats = {}
        for record in records:
            if str(record.get("status") or "").lower() not in FINAL_STATUSES:
                continue
            host = source_host(record.get("source"))
            if not host:
                continue
            lines = record.get("markets")
            if not isinstance(lines, list) or not lines:
                continue
            for line in lines:
                if not isinstance(line, dict):
                    continue
                current = stats.setdefault(host, DomainStats(host=host))
                current.judgments += 1
                verdict = str(line.get("verdict") or "").casefold()
                if verdict in ACCEPTED_VERDICTS:
                    current.accepted += 1
                    bounty = line.get("bounty")
                    if bounty and str(bounty) not in ("0", "0.0"):
                        current.bounties += 1
                else:
                    current.rejected += 1
                if line.get("zero_pay_reason"):
                    current.zero_pay += 1
        return stats

    def score_for(self, url):
        """Return the smoothed score for a URL's host (neutral if unknown)."""
        stats = self.stats.get(source_host(url))
        if not stats:
            return 0.0
        return stats.score

    def rank(self, evidence):
        """Order results by domain score and drop only known weak domains."""
        decorated = []
        for index, item in enumerate(evidence or []):
            if not isinstance(item, dict):
                continue
            host = source_host(item.get("url"))
            stats = self.stats.get(host)
            score = stats.score if stats else 0.0
            decorated.append((score, index, stats, item))
        decorated.sort(key=lambda entry: (-entry[0], entry[1]))

        kept = []
        dropped = []
        for entry in decorated:
            _, _, stats, item = entry
            if (
                stats
                and stats.judgments >= self.min_samples
                and stats.score <= self.drop_score
            ):
                dropped.append(entry)
            else:
                kept.append(item)

        if len(kept) < min(self.keep_minimum, len(decorated)):
            for entry in dropped:
                kept.append(entry[3])
                if len(kept) >= min(self.keep_minimum, len(decorated)):
                    break
        return kept
