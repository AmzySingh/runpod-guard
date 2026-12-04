from __future__ import annotations

import io
import json
import unittest
import urllib.error
import urllib.parse

from runpod_guard.api import MAX_LIST_PAGES, RunpodAPI, RunpodAPIError, RunpodPodNotFound


class Response:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(self.value).encode()


def page(pods, next_cursor=None):
    return {"pods": pods,
            "pagination": {"nextCursor": next_cursor, "hasNextPage": next_cursor is not None}}


def http_error(code, body):
    return urllib.error.HTTPError("url", code, "error", {},
                                  io.BytesIO(json.dumps(body).encode()))


class APITests(unittest.TestCase):
    def test_headers_and_v2_list_shape(self):
        seen = {}

        def opener(request, timeout):
            seen["url"] = request.full_url
            seen["authorization"] = request.get_header("Authorization")
            seen["user_agent"] = request.get_header("User-agent")
            return Response(page([{"id": "one"}]))

        api = RunpodAPI("secret", opener=opener)
        self.assertEqual(api.list_pods(), [{"id": "one"}])
        self.assertEqual(seen["url"], "https://api.runpod.io/v2/pods")
        self.assertEqual(seen["authorization"], "Bearer secret")
        self.assertEqual(seen["user_agent"], "runpod-guard/0.1")

    def test_list_follows_every_page(self):
        urls = []
        pages = [page([{"id": "a"}], "c1"), page([{"id": "b"}], "c/2"), page([{"id": "c"}])]

        def opener(request, timeout):
            urls.append(request.full_url)
            return Response(pages[len(urls) - 1])

        api = RunpodAPI("secret", opener=opener)
        self.assertEqual(["a", "b", "c"], [pod["id"] for pod in api.list_pods()])
        self.assertEqual(urls, [
            "https://api.runpod.io/v2/pods",
            "https://api.runpod.io/v2/pods?cursor=c1",
            "https://api.runpod.io/v2/pods?cursor=c%2F2",
        ])

    def test_pod_on_a_later_page_is_not_confirmed_absent(self):
        api = RunpodAPI("secret")
        responses = iter([page([{"id": "other"}], "next"), page([{"id": "pod"}])] * 8)
        api.request = lambda method, path, body=None: (
            None if method == "DELETE" else next(responses))
        self.assertFalse(api.delete_and_confirm("pod", sleeper=lambda _: None))

    def test_failed_later_page_is_never_read_as_absent(self):
        api = RunpodAPI("secret")
        calls = []

        def request(method, path, body=None):
            calls.append((method, path))
            if method == "DELETE":
                return {}
            if "cursor" in path:
                raise RunpodAPIError("server", 502)
            return page([{"id": "other"}], "next")

        api.request = request
        with self.assertRaises(RunpodAPIError):
            api.list_pods()
        self.assertFalse(api.delete_and_confirm("pod", attempts=3, sleeper=lambda _: None))

    def test_ambiguous_pagination_fails_closed(self):
        api = RunpodAPI("secret")
        for response in (
            {"pods": [{"id": "a"}]},
            {"pods": [{"id": "a"}], "pagination": {"hasNextPage": True, "nextCursor": None}},
            {"pods": [{"id": "a"}], "pagination": {"hasNextPage": True, "nextCursor": ""}},
            {"pods": [{"id": "a"}], "pagination": {"hasNextPage": None, "nextCursor": None}},
            {"pods": [{"id": "a"}], "pagination": {"hasNextPage": "false", "nextCursor": None}},
            {"pods": [{"id": "a"}], "pagination": []},
            {"pods": [], "pagination": {"hasNextPage": False, "nextCursor": "still-more"}},
            {"pods": [], "pagination": {"hasNextPage": False, "nextCursor": ""}},
        ):
            with self.subTest(response=response):
                api.request = lambda *_args, value=response: value
                with self.assertRaises(RunpodAPIError):
                    api.list_pods()

    def test_contradictory_terminal_page_does_not_prove_deletion(self):
        api = RunpodAPI("secret")
        api.request = lambda method, *_args: (
            {} if method == "DELETE" else
            {"pods": [], "pagination": {"hasNextPage": False, "nextCursor": "still-more"}})
        self.assertFalse(api.delete_and_confirm("pod", attempts=3, sleeper=lambda _: None))

    def test_documented_missing_pod_wordings_are_absence(self):
        for detail in ("pod not found", "The requested Pod does not exist.",
                       "  Pod  Not Found "):
            with self.subTest(detail=detail):
                def opener(_request, timeout, value=detail):
                    raise http_error(404, {"title": "Not Found", "status": 404,
                                           "detail": value})

                with self.assertRaises(RunpodPodNotFound):
                    RunpodAPI("secret", opener=opener).get_pod("example")

    def test_repeated_or_endless_cursor_fails_closed(self):
        api = RunpodAPI("secret")
        api.request = lambda *_args: page([{"id": "a"}], "same")
        with self.assertRaises(RunpodAPIError):
            api.list_pods()
        counter = iter(range(10_000))
        api.request = lambda *_args: page([], f"c{next(counter)}")
        with self.assertRaises(RunpodAPIError):
            api.list_pods()
        self.assertEqual(MAX_LIST_PAGES, next(counter))

    def test_http_error_does_not_include_key(self):
        def opener(_request, timeout):
            raise urllib.error.HTTPError("url", 403, "no", {}, None)

        with self.assertRaises(RunpodAPIError) as caught:
            RunpodAPI("top-secret", opener=opener).list_pods()
        self.assertNotIn("top-secret", str(caught.exception))
        self.assertEqual(403, caught.exception.status_code)
        self.assertFalse(caught.exception.retryable)

    def test_server_and_network_errors_are_retryable(self):
        self.assertTrue(RunpodAPIError("server", 500).retryable)
        self.assertTrue(RunpodAPIError("network").retryable)
        self.assertTrue(RunpodAPIError("request timeout", 408).retryable)
        self.assertTrue(RunpodAPIError("rate limited", 429).retryable)
        self.assertFalse(RunpodAPIError("bad request", 400).retryable)

    def test_only_get_pod_turns_404_into_confirmed_absence(self):
        def opener(_request, timeout):
            raise http_error(404, {"title": "Not Found", "status": 404,
                                   "detail": "pod not found"})

        api = RunpodAPI("secret", opener=opener)
        with self.assertRaises(RunpodPodNotFound) as caught:
            api.get_pod("example")
        self.assertEqual(404, caught.exception.status_code)
        with self.assertRaises(RunpodAPIError) as caught:
            api.start_pod("example")
        self.assertNotIsInstance(caught.exception, RunpodPodNotFound)

    def test_route_or_unexplained_404_is_not_pod_absence(self):
        for body in ({"title": "Not Found", "status": 404,
                      "detail": "The requested path was not found."},
                     {"message": "Pod not found"}, "not json",
                     {"title": "Not Found", "status": 404,
                      "detail": "Route /v2/pods/example not found"},
                     {"title": "Not Found", "status": 404,
                      "detail": "Pod lookup failed: upstream route not found"},
                     {"title": "Not Found", "status": 404,
                      "detail": "Pod example does not exist on this route"}):
            with self.subTest(body=body):
                def opener(_request, timeout, value=body):
                    if isinstance(value, str):
                        raise urllib.error.HTTPError("url", 404, "no", {},
                                                     io.BytesIO(value.encode()))
                    raise http_error(404, value)

                with self.assertRaises(RunpodAPIError) as caught:
                    RunpodAPI("secret", opener=opener).get_pod("example")
                self.assertNotIsInstance(caught.exception, RunpodPodNotFound)

    def test_malformed_get_pod_response_fails_closed(self):
        api = RunpodAPI("secret")
        for response in ([], {}, {"id": "different"}, "text"):
            with self.subTest(response=response):
                api.request = lambda *_args, value=response: value
                with self.assertRaises(RunpodAPIError) as caught:
                    api.get_pod("example")
                self.assertNotIsInstance(caught.exception, RunpodPodNotFound)

    def test_invalid_json_body_fails_closed(self):
        class Text(Response):
            def read(self):
                return b"<html>gateway</html>"

        api = RunpodAPI("secret", opener=lambda _request, timeout: Text(None))
        with self.assertRaises(RunpodAPIError):
            api.list_pods()

    def test_start_and_stop_use_the_v2_action_call(self):
        seen = []

        def opener(request, timeout):
            seen.append((request.get_method(), request.full_url, json.loads(request.data)))
            return Response({"id": "pod-1", "status": "EXITED"})

        api = RunpodAPI("secret", opener=opener)
        api.stop_pod("pod-1")
        api.start_pod("pod-1")
        url = "https://api.runpod.io/v2/pods/pod-1/action"
        self.assertEqual(seen, [("POST", url, {"action": "stop"}),
                                ("POST", url, {"action": "start"})])

    def test_delete_uses_v2_path(self):
        seen = []

        class Empty(Response):
            def read(self):
                return b""

        def opener(request, timeout):
            seen.append((request.get_method(), request.full_url))
            return Empty(None)

        RunpodAPI("secret", opener=opener).delete_pod("pod-1")
        self.assertEqual(seen, [("DELETE", "https://api.runpod.io/v2/pods/pod-1")])

    def test_gpu_availability_reads_pod_catalog(self):
        seen = []

        def opener(request, timeout):
            seen.append(urllib.parse.urlsplit(request.full_url))
            return Response({"gpus": [{"id": "NVIDIA L4", "availability": "HIGH"},
                                      {"id": "NVIDIA A40"}]})

        stock = RunpodAPI("secret", opener=opener).gpu_availability("COMMUNITY")
        self.assertEqual({"NVIDIA L4": "HIGH"}, stock)
        self.assertEqual("/v2/catalog/gpus", seen[0].path)
        self.assertEqual({"include": ["AVAILABILITY"], "product": ["POD"],
                          "cloud": ["COMMUNITY"]}, urllib.parse.parse_qs(seen[0].query))

    def test_delete_is_confirmed_by_listing(self):
        api = RunpodAPI("secret")
        calls = []
        api.delete_pod = lambda pod_id: calls.append(("delete", pod_id))
        api.list_pods = lambda: []
        self.assertTrue(api.delete_and_confirm("pod", sleeper=lambda _: None))
        self.assertEqual(calls, [("delete", "pod"), ("delete", "pod")])

    def test_unexpected_list_shape_fails_closed(self):
        api = RunpodAPI("secret")
        for response in ({"unexpected": "shape"}, [{"id": "v1-bare-list"}],
                         {"data": [{"id": "v1-wrapper"}]}, page([{}]), page([{"id": ""}]),
                         page("not-a-list")):
            with self.subTest(response=response):
                api.request = lambda *_args, value=response: value
                with self.assertRaises(RunpodAPIError):
                    api.list_pods()

    def test_timeout_during_delete_is_retried(self):
        api = RunpodAPI("secret")
        calls = []

        def delete(pod_id):
            calls.append(pod_id)
            if len(calls) == 1:
                raise TimeoutError

        api.delete_pod = delete
        api.list_pods = lambda: []
        self.assertTrue(api.delete_and_confirm("pod", sleeper=lambda _: None))
        self.assertEqual(len(calls), 2)

    def test_stop_is_confirmed_by_two_status_reads(self):
        api = RunpodAPI("secret")
        calls = []
        api.stop_pod = lambda pod_id: calls.append(pod_id)
        api.get_pod = lambda _pod_id: {"status": "EXITED"}
        self.assertTrue(api.stop_and_confirm("pod", sleeper=lambda _: None))
        self.assertEqual(calls, ["pod", "pod"])

    def test_stop_is_not_confirmed_by_legacy_or_transitional_status(self):
        for pod in ({"desiredStatus": "EXITED"}, {"status": "STOPPED"},
                    {"status": "RUNNING"}, {"status": "ERROR"}, {}):
            with self.subTest(pod=pod):
                api = RunpodAPI("secret")
                api.stop_pod = lambda _pod_id: None
                api.get_pod = lambda _pod_id, value=pod: value
                self.assertFalse(api.stop_and_confirm("pod", attempts=3,
                                                      sleeper=lambda _: None))

    def test_stop_conflict_on_already_stopped_pod_still_confirms(self):
        api = RunpodAPI("secret")
        api.stop_pod = lambda _pod_id: (_ for _ in ()).throw(RunpodAPIError("conflict", 409))
        api.get_pod = lambda _pod_id: {"status": "EXITED"}
        self.assertTrue(api.stop_and_confirm("pod", sleeper=lambda _: None))


if __name__ == "__main__":
    unittest.main()
