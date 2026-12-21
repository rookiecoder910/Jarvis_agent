"""Web/news retrieval reliability. No real network: providers and requests are patched."""
import datetime
import json
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

import requests

import ultron_policy
import ultron_retrieval as R
from ultron_tools import Tools


def hit(title, url, text=""):
    return {"title": title, "source": url, "text": text}


def provider(*outcomes):
    """A fake provider returning (or raising) each outcome in turn."""
    return Mock(side_effect=list(outcomes))


def feed(*items):
    body = "".join(
        "<item>" + "".join(f"<{tag}>{value}</{tag}>" for tag, value in item.items()) + "</item>" for item in items)
    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 200
    response.iter_content.return_value = [f"<rss><channel>{body}</channel></rss>".encode()]
    return response


def http_error(status):
    return requests.HTTPError(f"{status} Server Error: " + "x" * 400, response=Mock(status_code=status))


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Base(unittest.TestCase):
    def setUp(self):
        R.clear_cache()
        self.addCleanup(R.clear_cache)
        self.addCleanup(ultron_policy.uninstall)

    def providers(self, **named):
        patcher = patch.object(R, "WEB_PROVIDERS", list(named.items()))
        patcher.start()
        self.addCleanup(patcher.stop)
        return named


class WebSearch(Base):
    def test_all_providers_empty_is_a_failure_naming_each_provider(self):
        self.providers(alpha=provider([]), beta=provider([]))
        with self.assertRaises(ValueError) as caught:
            R.search_web("quiet topic")
        message = str(caught.exception)
        self.assertIn("returned nothing", message)
        self.assertIn("alpha: no results", message)
        self.assertIn("beta: no results", message)

    def test_failed_provider_falls_back_and_each_is_tried_once(self):
        good = [hit(f"Python release notes {i}", f"https://example.org/{i}", "python release") for i in range(3)]
        used = self.providers(alpha=provider(requests.ConnectTimeout("slow")), beta=provider(good), gamma=provider([]))
        rows = R.search_web("python release")
        self.assertEqual([r["provider"] for r in rows], ["beta"] * 3)
        self.assertEqual((used["alpha"].call_count, used["beta"].call_count, used["gamma"].call_count), (1, 1, 0))
        for row in rows:
            self.assertEqual((row["kind"], row["evidence"]), ("snippet", "snippet"))
            self.assertTrue({"title", "source", "text"} <= set(row))

    def test_failure_reasons_are_short_and_name_the_provider(self):
        blocked = type("RatelimitException", (Exception,), {})
        self.providers(alpha=provider(requests.ReadTimeout("t")), beta=provider(http_error(503)),
                       gamma=provider(blocked("202 Ratelimit")), delta=provider(http_error(429)),
                       eps=provider(requests.ConnectionError("dns " + "y" * 500)))
        with self.assertRaises(ValueError) as caught:
            R.search_web("anything")
        message = str(caught.exception)
        for part in ("failed", "alpha: timeout", "beta: HTTP 503", "gamma: blocked (rate-limited)",
                     "delta: blocked (HTTP 429)", "eps: connection failed"):
            self.assertIn(part, message)
        self.assertNotIn("Traceback", message)
        self.assertNotIn("xxxx", message)
        self.assertLess(len(message), 500)

    def test_overall_budget_stops_fallback_and_shrinks_provider_timeouts(self):
        clock, given = Clock(), []

        def slow(query, timeout):
            given.append(timeout)
            clock.t += 5.5
            raise requests.ReadTimeout("slow")

        used = self.providers(alpha=Mock(side_effect=slow), beta=Mock(side_effect=slow),
                              gamma=Mock(side_effect=slow), delta=Mock(side_effect=slow))
        with patch.object(R, "_now", clock), self.assertRaises(ValueError) as caught:
            R.search_web("slow topic")
        # 12 s budget, 6 s cap: 6.0, then 6.0, then only the 1.0 s that is left, then nothing.
        self.assertEqual(given, [6.0, 6.0, 1.0])
        self.assertEqual(used["delta"].call_count, 0)
        self.assertIn("delta: skipped, time budget used", str(caught.exception))
        self.assertLessEqual(sum(given), R.SEARCH_BUDGET_SECONDS + R.PROVIDER_TIMEOUT_SECONDS)

    def test_a_provider_that_ignores_its_timeout_is_abandoned(self):
        release = threading.Event()
        self.addCleanup(release.set)
        with self.assertRaises(TimeoutError):
            R._bounded(release.wait, 0.05)
        self.assertEqual(R._why(TimeoutError("x")), "timeout")

    def test_duplicates_by_link_and_by_title_are_removed(self):
        self.providers(alpha=provider([
            hit("Python 3.14 released today", "https://www.example.org/news/?utm_source=x&fbclid=1"),
            hit("A different headline entirely here", "http://example.org/news"),            # same page
            hit("Python 3.14 Released Today!", "https://mirror.example.net/python"),         # same title
            hit("Python 3.14 release schedule", "https://example.org/news?page=2&gclid=9"),  # distinct
            hit("Home", "https://one.example.org/"), hit("Home", "https://two.example.org/"),
        ]))
        self.assertEqual([r["source"] for r in R.search_web("python")], [
            "https://www.example.org/news/?utm_source=x&fbclid=1", "https://example.org/news?page=2&gclid=9",
            "https://one.example.org/", "https://two.example.org/"])
        self.assertEqual(R._url_key("HTTPS://WWW.Example.org/a/?utm_medium=m&b=1#top"), R._url_key("http://example.org/a?b=1"))

    def test_unusable_links_are_dropped_without_dns(self):
        bad = ["/l/?uddg=relative", "ftp://example.org/x", "https://user:pw@example.org/", "http://localhost/admin",
               "http://192.168.1.10/", "http://127.0.0.1/", "https://example.org:8443/", "javascript:alert(1)",
               "http://printer.local/", "", None, "https://exa mple.org/"]
        self.providers(alpha=provider([hit("Bad link", u) for u in bad] + [hit("", "https://example.org/untitled"),
                                                                           hit("Good link", "https://example.org/ok")]))
        with patch("ultron_retrieval.socket.getaddrinfo", side_effect=AssertionError("no DNS for search results")):
            rows = R.search_web("links")
        self.assertEqual([r["source"] for r in rows], ["https://example.org/ok"])

    def test_only_unusable_links_counts_as_no_results(self):
        self.providers(alpha=provider([hit("Bad", "/relative")]))
        with self.assertRaisesRegex(ValueError, "alpha: no results"):
            R.search_web("links")

    def test_cache_hit_skips_providers_and_returns_copies(self):
        used = self.providers(alpha=provider([hit(f"Result {i} about cats", f"https://example.org/{i}") for i in range(3)]))
        first = R.search_web("Cats  today")
        first[0]["title"] = "mutated"
        first.clear()
        second = R.search_web("  cats TODAY ")
        self.assertEqual(used["alpha"].call_count, 1)
        self.assertEqual(len(second), 3)
        self.assertEqual(second[0]["title"], "Result 0 about cats")

    def test_cache_expires_is_bounded_and_never_stores_failures(self):
        clock = Clock()
        used = self.providers(alpha=provider([], [hit("Later answer", "https://example.org/a")],
                                             [hit("Fresh answer", "https://example.org/b")]))
        with patch.object(R, "_now", clock):
            with self.assertRaises(ValueError):
                R.search_web("flaky")
            self.assertEqual(R.search_web("flaky")[0]["title"], "Later answer")   # the failure was not cached
            clock.t += R.SEARCH_CACHE_SECONDS + 1
            self.assertEqual(R.search_web("flaky")[0]["title"], "Fresh answer")   # expired
            self.assertEqual(used["alpha"].call_count, 3)
            for i in range(R.CACHE_ENTRIES + 20):
                R._cache.put(("web", str(i)), [i], 60)
            self.assertEqual(len(R._cache.rows), R.CACHE_ENTRIES)

    def test_results_are_ranked_by_query_terms_with_stable_ties(self):
        self.providers(alpha=provider([
            hit("Gardening tips", "https://a.example.org/", "soil and seeds"),
            hit("Stable release", "https://b.example.org/", "the newest python build"),
            hit("Cooking", "https://c.example.org/", "pasta"),
            hit("Latest stable Python release", "https://d.example.org/", "download"),
        ]))
        rows = R.search_web("latest stable Python release")
        self.assertEqual([r["source"][8] for r in rows], ["d", "b", "a", "c"])

    def test_sparse_first_provider_is_merged_with_the_next(self):
        self.providers(alpha=provider([hit("Only one about tea", "https://a.example.org/")]),
                       beta=provider([hit("Only one about tea", "https://a.example.org/"),
                                      hit("Second tea page here", "https://b.example.org/"),
                                      hit("Third tea page there", "https://c.example.org/")]))
        self.assertEqual([r["provider"] for r in R.search_web("tea")], ["alpha", "beta", "beta"])

    def test_tool_reports_the_named_failure_instead_of_an_empty_list(self):
        self.providers(alpha=provider([]))
        tools = Tools(Mock(), MagicMock(), "question", Mock(), threading.Event())
        payload = json.loads(tools.execute({"function": {"name": "web_search", "arguments": {"query": "quiet"}}}))
        self.assertFalse(payload["ok"])
        self.assertIn("alpha: no results", payload["error"])


class News(Base):
    def test_dates_age_publisher_and_labels(self):
        now = datetime.datetime.now(datetime.timezone.utc)
        old = (now - datetime.timedelta(days=3, hours=1)).strftime("%a, %d %b %Y %H:%M:%S GMT")
        response = feed(
            {"title": "Fresh story - Pub", "link": "https://news.example.com/a", "pubDate": now.strftime("%a, %d %b %Y %H:%M:%S GMT"), "source": "Pub"},
            {"title": "Older story - Pub", "link": "https://news.example.com/b", "pubDate": old, "source": "Pub"},
            {"title": "Undated story - Pub", "link": "https://news.example.com/c", "pubDate": "sometime soon"},
            {"title": "Fresh story - Pub", "link": "https://news.example.com/a?utm_source=rss", "pubDate": old},   # duplicate
            {"title": "", "link": "https://news.example.com/d"},                                                  # no title
            {"title": "No usable link", "link": "http://localhost/e"},
        )
        with patch("ultron_retrieval.requests.get", return_value=response) as get:
            rows = R.search_news("budget")
        self.assertEqual(get.call_count, 1)
        self.assertEqual(get.call_args.kwargs["params"]["q"], "budget when:1d")
        self.assertEqual([r["title"] for r in rows], ["Fresh story - Pub", "Older story - Pub", "Undated story - Pub"])
        self.assertEqual((rows[0]["age_days"], rows[1]["age_days"]), (0, 3))
        self.assertTrue(rows[1]["published"].endswith("+00:00"))
        self.assertEqual(datetime.datetime.fromisoformat(rows[1]["published"]).date(), (now - datetime.timedelta(days=3, hours=1)).date())
        self.assertEqual((rows[2]["published"], rows[2]["publisher"]), ("", ""))
        self.assertNotIn("age_days", rows[2])
        for row in rows:
            self.assertEqual(row["evidence"], "headline")
            self.assertTrue(row["kind"].startswith("headline"))
        self.assertEqual(rows[0]["publisher"], "Pub")

    def test_date_parsing(self):
        self.assertEqual(R._news_date("Sat, 21 Nov 2026 08:00:00 GMT")[0], "2026-11-21T08:00:00+00:00")
        self.assertEqual(R._news_date("Sat, 21 Nov 2026 13:30:00 +0530")[0], "2026-11-21T13:30:00+05:30")
        self.assertEqual(R._news_date("2026-11-21T08:00:00Z")[0], "2026-11-21T08:00:00+00:00")
        self.assertEqual(R._news_date("21 Nov 2026 08:00:00")[0], "2026-11-21T08:00:00+00:00")   # no zone: UTC
        future = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=2)).isoformat()
        self.assertEqual(R._news_date(future)[1], 0)
        for junk in ("", None, "yesterday", "32 Foo 2026"):
            self.assertEqual(R._news_date(junk), ("", None))

    def test_one_retry_after_a_transient_failure(self):
        good = feed({"title": "Story after retry", "link": "https://news.example.com/a"})
        with patch("ultron_retrieval.requests.get", side_effect=[requests.ConnectTimeout("slow"), good]) as get:
            self.assertEqual(R.search_news("retry")[0]["title"], "Story after retry")
        self.assertEqual(get.call_count, 2)

    def test_retry_is_bounded_and_failure_is_named_and_not_cached(self):
        with patch("ultron_retrieval.requests.get", side_effect=[http_error(503)] * 5) as get:
            with self.assertRaises(ValueError) as caught:
                R.search_news("down")
        self.assertEqual(get.call_count, 2)
        self.assertIn("google-news: HTTP 503", str(caught.exception))
        self.assertIn("google-news (retry): HTTP 503", str(caught.exception))
        self.assertLess(len(str(caught.exception)), 400)
        good = feed({"title": "Back again", "link": "https://news.example.com/a"})
        with patch("ultron_retrieval.requests.get", return_value=good):
            self.assertEqual(R.search_news("down")[0]["title"], "Back again")

    def test_permanent_failure_is_not_retried(self):
        with patch("ultron_retrieval.requests.get", side_effect=[http_error(404)] * 3) as get:
            with self.assertRaisesRegex(ValueError, "google-news: HTTP 404"):
                R.search_news("gone")
        self.assertEqual(get.call_count, 1)
        broken = feed()
        broken.iter_content.return_value = [b"<html>not a feed"]
        with patch("ultron_retrieval.requests.get", return_value=broken):
            with self.assertRaisesRegex(ValueError, "malformed response"):
                R.search_news("garbage")

    def test_empty_day_widens_once_then_fails_clearly(self):
        with patch("ultron_retrieval.requests.get", side_effect=lambda *a, **k: feed()) as get:
            with self.assertRaisesRegex(ValueError, "returned nothing.*google-news: no results for when:1d"):
                R.search_news("obscure")
        self.assertEqual([c.kwargs["params"]["q"] for c in get.call_args_list], ["obscure when:1d", "obscure when:7d"])
        with patch("ultron_retrieval.requests.get", side_effect=lambda *a, **k: feed()) as get:
            with self.assertRaises(ValueError):
                R.search_news("obscure when:30d")
        self.assertEqual(get.call_count, 1)   # an explicit period is respected

    def test_budget_exhausted_prevents_the_retry(self):
        clock = Clock()

        def slow(*a, **k):
            clock.t += R.NEWS_BUDGET_SECONDS
            raise requests.ReadTimeout("slow")

        with patch.object(R, "_now", clock), patch("ultron_retrieval.requests.get", side_effect=slow) as get:
            with self.assertRaisesRegex(ValueError, "google-news: timeout"):
                R.search_news("slow")
        self.assertEqual(get.call_count, 1)

    def test_news_cache_is_shorter_and_separate_from_web(self):
        clock = Clock()
        with patch.object(R, "_now", clock), \
                patch("ultron_retrieval.requests.get", side_effect=lambda *a, **k: feed({"title": "A story", "link": "https://news.example.com/a"})) as get:
            R.search_news("topic")
            R.search_news("Topic")
            self.assertEqual(get.call_count, 1)
            clock.t += R.NEWS_CACHE_SECONDS + 1
            R.search_news("topic")
            self.assertEqual(get.call_count, 2)


class PolicyAndPages(Base):
    def offline(self):
        config = Mock()
        config.get.side_effect = lambda section, key=None, default=None: "offline" if section == "mode" else default
        ultron_policy.install(config)

    def test_offline_mode_blocks_every_network_lookup_before_any_request(self):
        used = self.providers(alpha=provider([hit("Should not run", "https://example.org/")]))
        self.offline()
        with patch("ultron_retrieval.requests.get") as get, patch("ultron_retrieval.requests.Session") as session:
            for call, value in ((R.search_web, "anything"), (R.search_news, "anything"), (R.read_web, "https://example.org/")):
                with self.assertRaisesRegex(ultron_policy.Denied, "Offline mode is on"):
                    call(value)
        self.assertEqual((used["alpha"].call_count, get.call_count, session.call_count), (0, 0, 0))
        self.assertTrue(issubclass(ultron_policy.Denied, PermissionError))

    def test_offline_mode_does_not_serve_the_cache_and_no_policy_allows(self):
        self.providers(alpha=provider([hit("Cached answer here", "https://example.org/")]))
        self.assertEqual(len(R.search_web("cached")), 1)
        self.offline()
        with self.assertRaises(ultron_policy.Denied):
            R.search_web("cached")
        ultron_policy.uninstall()
        self.assertEqual(len(R.search_web("cached")), 1)

    def test_read_web_marks_page_evidence(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status_code, response.encoding = 200, "utf-8"
        response.headers = {"Content-Type": "text/html"}
        response.iter_content.return_value = [b"<html><head><script>ignore()</script></head><body><p>Hello page</p></body></html>"]
        session = MagicMock()
        session.__enter__.return_value = session
        session.get.return_value = response
        with patch("ultron_retrieval.requests.Session", return_value=session), \
                patch("ultron_retrieval.public_url", side_effect=lambda u: u):
            page = R.read_web("https://example.org/page")
        self.assertEqual((page["kind"], page["evidence"], page["source"]), ("page", "page", "https://example.org/page"))
        self.assertEqual(page["text"], "Hello page")
        self.assertFalse(page["truncated"])

    def test_public_url_rules_unchanged(self):
        with patch("ultron_retrieval.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            self.assertEqual(R.public_url("https://example.com/x"), "https://example.com/x")
        with patch("ultron_retrieval.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("10.0.0.5", 443))]):
            with self.assertRaisesRegex(ValueError, "Private/local"):
                R.public_url("https://intranet.example.com/")
        for url in ("file:///C:/x", "https://u:p@example.com", "http://example.com:8080"):
            with self.assertRaises(ValueError):
                R.public_url(url)


class Prefetch(unittest.TestCase):
    """The agent's automatic lookup must not present an empty answer as evidence."""

    def run_prefetch(self, tool_result):
        import ultron_agent
        brain = MagicMock()
        brain.cfg.get.side_effect = lambda *a: {("brain", "provider", "ollama"): "openai"}.get(a, a[-1] if len(a) > 2 else None)
        brain.cfg.title = "sir"
        brain.personal.snapshot.return_value = {"facts": []}
        brain.model_history.return_value = []
        brain.standalone.side_effect = lambda ask: ask
        brain._cancel = threading.Event()
        seen = {}

        def chat(messages, token, cancel, **kwargs):
            seen["user"] = messages[-1]["content"]
            token("Done.")

        brain.llm.chat_stream.side_effect = chat
        with patch("ultron_tools.search_web", side_effect=tool_result), patch("ultron_tools.DocumentIndex"):
            ultron_agent.run_agent(brain, "what is the latest stable Python release", Mock())
        return seen["user"]

    def test_empty_result_is_reported_as_unverified(self):
        text = self.run_prefetch(lambda q: [])
        self.assertIn("returned nothing", text)
        self.assertIn("could not verify", text)
        self.assertNotIn("Retrieved", text)

    def test_failure_text_names_the_provider(self):
        text = self.run_prefetch(ValueError("Web search failed for 'x'. Providers tried: alpha: timeout."))
        self.assertIn("lookup failed", text)
        self.assertIn("alpha: timeout", text)
        self.assertIn("could not verify", text)

    def test_real_results_are_still_handed_over(self):
        text = self.run_prefetch(lambda q: [{"title": "Python 3.14", "source": "https://example.org/", "text": "t", "kind": "snippet"}])
        self.assertIn("Retrieved web search snippets", text)
        self.assertIn("https://example.org/", text)


if __name__ == "__main__":
    unittest.main()
