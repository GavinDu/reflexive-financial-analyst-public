"""#273: optional NewsDB failure must be visible and transactional."""

from test_hidden_mvp_positive_kernel_atomic_263 import record, run


def active():
    return [record(0, 0., .8), record(1, 2., .9)]


class DB:
    def __init__(self, close_fails=False):
        self.closes = 0
        self.close_fails = close_fails

    def close(self):
        self.closes += 1
        if self.close_fails:
            raise RuntimeError('mock cleanup error')


def test_explicit_price_only_mode_is_not_claimed_as_provider_news(monkeypatch):
    result = run(monkeypatch, active())
    assert result['news_source_status'] == 'explicit'
    assert result['news_source_error_type'] is None
    assert not result['historical_event_response_source_truth_attested']


def test_optional_news_source_success_marks_loaded_and_closes_db(monkeypatch):
    db = DB()
    called = []
    def fetch(db_object, close, *, available_asof):
        called.append(available_asof)
        assert db_object is db
        return [{'date': '2026-02-05', 'source': 'newsdb', 'confidence': .8}]
    raw = []
    result = run(monkeypatch, active(), news_auto=True,
                 news_db_factory=lambda *a: db, db_news_loader=fetch, raw_tap=raw)
    assert result['news_source_status'] == 'available'
    assert result['news_source_error_type'] is None
    assert db.closes == 1
    assert len(called) == 1
    assert len(raw) == 1 and raw[0]['source'] == 'newsdb'


def test_query_failure_closes_db_and_never_uses_partial_external_events(monkeypatch):
    db = DB()
    def crash(*args, **kwargs):
        raise RuntimeError('source failure')
    raw = []
    result = run(monkeypatch, active(), news_auto=True,
                 news_db_factory=lambda *a: db, db_news_loader=crash, raw_tap=raw)
    assert result['news_source_status'] == 'unavailable'
    assert result['news_source_error_type'] == 'RuntimeError'
    assert raw == []
    assert db.closes == 1
    assert not result['broker_execution_allowed']


def test_close_error_prevents_using_uncommitted_event_source(monkeypatch):
    db = DB(close_fails=True)
    raw = []
    result = run(monkeypatch, active(), news_auto=True,
                 news_db_factory=lambda *a: db,
                 db_news_loader=lambda *a, **kw: [{'source':'newsdb', 'confidence': .9}],
                 raw_tap=raw)
    assert result['news_source_status'] == 'unavailable'
    assert result['news_source_error_type'] == 'RuntimeError'
    assert raw == [] and db.closes == 1


def test_constructor_failure_does_not_fake_no_news(monkeypatch):
    def crash(*args):
        raise OSError('no database')
    result = run(monkeypatch, active(), news_auto=True, news_db_factory=crash)
    assert result['news_source_status'] == 'unavailable'
    assert result['news_source_error_type'] == 'OSError'


def test_non_list_feed_payload_is_inconclusive_not_appended(monkeypatch):
    db = DB()
    raw = []
    result = run(monkeypatch, active(), news_auto=True,
                 news_db_factory=lambda *a: db,
                 db_news_loader=lambda *a, **kw: {'not': 'events'},
                 raw_tap=raw)
    assert result['news_source_status'] == 'unavailable'
    assert result['news_source_error_type'] == 'TypeError'
    assert raw == [] and db.closes == 1


def test_unbounded_exception_class_name_is_not_exported(monkeypatch):
    hostile = type("x" * 81, (RuntimeError,), {})

    def crash(*args):
        raise hostile("untrusted source details")

    result = run(monkeypatch, active(), news_auto=True, news_db_factory=crash)
    assert result["news_source_status"] == "unavailable"
    assert result["news_source_error_type"] == "Exception"
    assert result["broker_execution_allowed"] is False
