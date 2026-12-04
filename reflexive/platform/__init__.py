"""Daily always-on platform: the event loop around the portfolio.

- daily: snapshot -> 10-factor state -> Bayesian mispricing -> regime ->
  portfolio VaR/ES -> energy-shock watch -> briefing markdown.
  Entry point: python -m reflexive.platform.daily
- portfolio: manual holdings book, net-worth section, risk numbers.

Reads the news DB (news_loader, owned by the separate news agent) but
never writes it.
"""
