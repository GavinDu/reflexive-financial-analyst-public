"""The 41 places hedge funds and the wider industry look for strategies.

``call`` is what we do with each source now. ``claim_class`` says how much of a
size claimed there is kept before ranking. The evidence behind every row (who
uses it, what it costs, how well it held up) is summarized in
docs/research/idea-discovery.md.
"""

from __future__ import annotations

from .contracts import SourceChannel

_ROWS: tuple[tuple[str, str, str, str, str], ...] = (
    # published research
    ("working-papers", "research", "Working papers: arXiv, SSRN, NBER, central banks", "start", "published"),
    ("journals", "research", "Academic and practitioner journals", "later", "published"),
    ("factor-libraries", "research", "Factor libraries: Open Source Asset Pricing, JKP", "start", "published"),
    ("strategy-catalogs", "research", "Strategy catalogs such as Quantpedia", "next", "published"),
    ("fund-research", "research", "Research that funds publish", "next", "published"),
    ("broker-research", "research", "Bank and broker research", "skip", "bank_product"),
    # people and crowds
    ("alpha-capture", "people", "Alpha capture: scoring the trade ideas brokers send", "skip", "unsized"),
    ("outside-managers", "people", "Outside managers", "skip", "bank_product"),
    ("crowd-signals", "people", "Crowdsourced signals", "skip", "crowd"),
    ("contests", "people", "Contests", "later", "crowd"),
    ("investor-clubs", "people", "Investor clubs", "later", "crowd"),
    ("social-media", "people", "Reddit and social media", "later", "crowd"),
    ("expert-networks", "people", "Expert networks", "skip", "unsized"),
    ("conferences", "people", "Conferences and universities", "later", "published"),
    # company and government filings
    ("company-reports", "filings", "Annual and quarterly reports", "next", "published"),
    ("insider-trades", "filings", "Insider trades", "next", "published"),
    ("fund-holdings", "filings", "Fund holdings (13F)", "later", "published"),
    ("congress-trades", "filings", "Congress members' trades", "skip", "unsized"),
    ("patents-courts-contracts", "filings", "Patents, court records, contracts, drug approvals", "later", "unsized"),
    # market data, positioning and flows
    ("daily-prices", "market-data", "Daily prices and volume", "start", "published"),
    ("forced-flows", "market-data", "Forced flows: rebalancing, month end, index changes", "start", "published"),
    ("index-additions", "market-data-note", "Index additions, a forced flow whose size collapsed", "start", "index_addition"),
    ("futures-positioning", "market-data", "Futures positioning (CFTC)", "start", "published"),
    ("short-interest", "market-data", "Short interest and share lending", "next", "published"),
    ("options-prices", "market-data", "Options prices", "later", "published"),
    ("order-books", "market-data", "Order books and tick data", "skip", "unsized"),
    ("prime-broker-crowding", "market-data", "Crowding reports from prime brokers", "skip", "unsized"),
    ("crypto-activity", "market-data", "Crypto: chain activity, funding rates", "later", "unsized"),
    # macro, events and news
    ("macro-first-release", "macro", "Macro data as first released", "start", "published"),
    ("central-bank-text", "macro", "Central bank text", "later", "published"),
    ("prediction-markets", "macro", "Prediction markets", "next", "unsized"),
    ("news-feeds", "macro", "Scored news feeds", "later", "published"),
    # alternative data
    ("card-and-web-data", "alternative", "Card spending and web-scraped prices, jobs, reviews", "skip", "unsized"),
    ("satellite-location", "alternative", "Satellite and location data", "skip", "unsized"),
    ("search-attention", "alternative", "Search and web attention", "later", "published"),
    ("data-marketplaces", "alternative", "Data marketplaces", "skip", "unsized"),
    # banks and product makers
    ("bank-indexes", "products", "Strategies that banks sell as indexes", "later", "bank_product"),
    ("specialized-funds", "products", "New specialized funds", "later", "bank_product"),
    # inside the firm
    ("own-past-tests", "inside", "Failed tests and past trades", "start", "unsized"),
    ("ai-agents", "inside", "AI agents that propose ideas", "next", "unsized"),
    ("formula-search", "inside", "Automated formula search", "skip", "crowd"),
    ("published-code", "inside", "Published strategy code", "next", "published"),
)

_ALL = {r[0]: SourceChannel(source_id=r[0], group=r[1], name=r[2], call=r[3], claim_class=r[4])
        for r in _ROWS}

# Index additions share the forced-flow row of the list but keep their own rule
# (only the last ten years count), so they are looked up here and not listed.
SOURCES: dict[str, SourceChannel] = {
    k: v for k, v in _ALL.items() if v.group != "market-data-note"}


def source(source_id: str) -> SourceChannel:
    try:
        return _ALL[source_id]
    except KeyError:
        raise ValueError(f"unknown source {source_id!r}: add it to reflexive.ideas.sources "
                         "with a call and a claim class") from None
