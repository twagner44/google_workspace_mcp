"""Tests for search_gmail_messages header enrichment (include_headers flag)."""

import re
from unittest.mock import Mock
from googleapiclient.errors import HttpError
from httplib2 import Response

import pytest

from gmail.gmail_helpers import GMAIL_METADATA_HEADERS
from gmail.gmail_tools import (
    GMAIL_SEARCH_HEADER_BATCH_SIZE,
    get_gmail_messages_content_batch,
    search_gmail_messages,
)


def _unwrap(tool):
    """Unwrap FunctionTool + decorators to the original async function."""
    fn = tool.fn if hasattr(tool, "fn") else tool
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _headers(**overrides):
    header_map = {
        "Subject": "Example subject",
        "From": "sender@example.com",
        "Date": "Fri, 28 Mar 2026 10:00:00 -0400",
    }
    header_map.update(overrides)
    return [{"name": name, "value": value} for name, value in header_map.items()]


def _metadata_response(message_id: str, headers=None):
    return {
        "id": message_id,
        "payload": {"headers": headers or _headers()},
    }


class _FakeBatch:
    def __init__(self, callback):
        self._callback = callback
        self._requests = []

    @property
    def request_ids(self):
        return [request_id for request_id, _ in self._requests]

    def add(self, request, request_id):
        self._requests.append((request_id, request))

    def execute(self):
        for request_id, request in self._requests:
            try:
                response = request.execute()
                self._callback(request_id, response, None)
            except Exception as exc:
                self._callback(request_id, None, exc)


def _build_service(*, list_response, message_responses=None, batch_factory=None):
    message_responses = message_responses or {}

    service = Mock()
    batches = []
    service.executed = []

    def message_list(**kwargs):
        request = Mock()
        def execute():
            service.executed.append(("list", kwargs["maxResults"]))
            return list_response

        request.execute.side_effect = execute
        return request

    def message_get(**kwargs):
        request = Mock()
        response = message_responses[(kwargs["id"], kwargs["format"])]
        def execute():
            service.executed.append((kwargs["format"], kwargs["id"]))
            if isinstance(response, Exception):
                raise response
            return response

        request.execute.side_effect = execute
        return request

    def recording_batch_factory(callback):
        batch = _FakeBatch(callback)
        batches.append(batch)
        return batch

    service.users().messages().list.side_effect = message_list
    service.users().messages().get.side_effect = message_get
    service.new_batch_http_request.side_effect = (
        batch_factory or recording_batch_factory
    )
    # Batches created during the call, in order, for batch-boundary assertions.
    service.created_batches = batches
    return service


def _get_call_kwargs(service):
    """All kwargs passed to messages().get(), in call order."""
    return [
        call.kwargs
        for call in service.users.return_value.messages.return_value.get.call_args_list
    ]


def _list_response(message_ids, next_page_token=None):
    response = {
        "messages": [{"id": mid, "threadId": f"thread-{mid}"} for mid in message_ids]
    }
    if next_page_token:
        response["nextPageToken"] = next_page_token
    return response


async def _run_search(service, **kwargs):
    return await _unwrap(search_gmail_messages)(
        service=service,
        query="test query",
        user_google_email="user@example.com",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_default_output_is_unchanged():
    """Preserve IDs, links and ordering in the discovery response."""
    service = _build_service(list_response=_list_response(["msg-1", "msg-2"]))

    result = await _run_search(service)

    expected = "\n".join(
        [
            "Found 2 messages matching 'test query':",
            "",
            "📧 MESSAGES:",
            "  1. Message ID: msg-1",
            "     Web Link: https://mail.google.com/mail/u/0/#all/msg-1",
            "     Thread ID: thread-msg-1",
            "     Thread Link: https://mail.google.com/mail/u/0/#all/thread-msg-1",
            "",
            "  2. Message ID: msg-2",
            "     Web Link: https://mail.google.com/mail/u/0/#all/msg-2",
            "     Thread ID: thread-msg-2",
            "     Thread Link: https://mail.google.com/mail/u/0/#all/thread-msg-2",
            "",
            "💡 USAGE:",
            "  • Select the messages needed for the task. Read only those IDs.",
            "    get_gmail_messages_content_batch(message_ids=[selected IDs], format='metadata')",
            "  • Pass the Thread IDs to get_gmail_thread_content() (single) or get_gmail_threads_content_batch() (batch)",
        ]
    )
    assert result == expected


@pytest.mark.asyncio
async def test_default_makes_no_metadata_fetches():
    service = _build_service(list_response=_list_response(["msg-1"]))

    await _run_search(service)

    assert service.users.return_value.messages.return_value.get.call_count == 0
    assert service.new_batch_http_request.call_count == 0


@pytest.mark.asyncio
async def test_include_headers_returns_subject_sender_and_date():
    service = _build_service(
        list_response=_list_response(["msg-1", "msg-2"]),
        message_responses={
            ("msg-1", "metadata"): _metadata_response(
                "msg-1", headers=_headers(Subject="First subject")
            ),
            ("msg-2", "metadata"): _metadata_response(
                "msg-2",
                headers=_headers(
                    Subject="Second subject",
                    From="other@example.com",
                    Date="Sat, 29 Mar 2026 09:00:00 -0400",
                ),
            ),
        },
    )

    result = await _run_search(service, include_headers=True)

    assert "Subject: First subject" in result
    assert "Subject: Second subject" in result
    assert "From: sender@example.com" in result
    assert "From: other@example.com" in result
    assert "Date: Fri, 28 Mar 2026 10:00:00 -0400" in result
    assert "Date: Sat, 29 Mar 2026 09:00:00 -0400" in result
    # IDs and links are still present alongside the headers.
    assert "Message ID: msg-1" in result
    assert "Thread ID: thread-msg-1" in result

    get_calls = _get_call_kwargs(service)
    assert [call["format"] for call in get_calls] == ["metadata", "metadata"]
    # Every fetch must request the metadata header allowlist, which is what
    # actually makes Subject/From/Date available on the response.
    for call in get_calls:
        assert call["metadataHeaders"] == GMAIL_METADATA_HEADERS
        for required in ("Subject", "From", "Date"):
            assert required in call["metadataHeaders"]


def test_batch_size_stays_under_measured_429_threshold():
    """Pin the chunk size itself, not just the splitting logic.

    Measured live against a real account: chunks of 25 (the general
    GMAIL_BATCH_SIZE) returned 429 "Too many concurrent requests for user"
    for 9 of 50 metadata gets, because the batch endpoint runs every get in
    a chunk concurrently server-side. Chunks of 10 returned 50/50 clean.
    Raising this constant back toward 25 reintroduces that failure, so it is
    asserted here rather than left to a comment.
    """
    assert 1 <= GMAIL_SEARCH_HEADER_BATCH_SIZE <= 10


@pytest.mark.asyncio
async def test_header_fetches_are_chunked_at_batch_size(monkeypatch):
    """Chunking is what keeps us under Gmail's per-user concurrency limit.

    Batches larger than GMAIL_SEARCH_HEADER_BATCH_SIZE reproducibly return
    429 "Too many concurrent requests for user", so the split must hold.
    """
    import gmail.gmail_tools as gmail_tools

    monkeypatch.setattr(gmail_tools, "GMAIL_REQUEST_DELAY", 0)

    message_ids = [f"msg-{i}" for i in range(GMAIL_SEARCH_HEADER_BATCH_SIZE + 1)]
    service = _build_service(
        list_response=_list_response(message_ids),
        message_responses={
            (mid, "metadata"): _metadata_response(mid) for mid in message_ids
        },
    )

    result = await _run_search(service, include_headers=True)

    batch_sizes = [len(batch.request_ids) for batch in service.created_batches]
    assert batch_sizes == [GMAIL_SEARCH_HEADER_BATCH_SIZE, 1]
    # Chunk boundaries must not drop or duplicate any ID.
    batched_ids = [
        mid for batch in service.created_batches for mid in batch.request_ids
    ]
    assert batched_ids == message_ids
    assert len(_get_call_kwargs(service)) == len(message_ids)
    assert "Headers: unavailable" not in result
    assert result.count("Subject: Example subject") == len(message_ids)


@pytest.mark.asyncio
async def test_partial_metadata_failure_degrades_per_row(monkeypatch):
    import gmail.gmail_tools as gmail_tools

    monkeypatch.setattr(gmail_tools, "GMAIL_REQUEST_DELAY", 0)
    service = _build_service(
        list_response=_list_response(["msg-1", "msg-2"]),
        message_responses={
            ("msg-1", "metadata"): _metadata_response("msg-1"),
            ("msg-2", "metadata"): Exception("boom"),
        },
    )

    result = await _run_search(service, include_headers=True)

    assert "Subject: Example subject" in result
    assert "Headers: unavailable (metadata fetch failed)" in result
    # The failing message's row survives with its IDs intact.
    assert "Message ID: msg-2" in result
    assert "Thread ID: thread-msg-2" in result


@pytest.mark.asyncio
async def test_transient_batch_failure_recovers_on_retry(monkeypatch):
    """A 429 inside the batch is retried sequentially and recovers."""
    import gmail.gmail_tools as gmail_tools

    monkeypatch.setattr(gmail_tools, "GMAIL_REQUEST_DELAY", 0)

    calls = {"count": 0}

    def flaky_get(**kwargs):
        request = Mock()
        calls["count"] += 1
        if calls["count"] == 1:
            request.execute.side_effect = HttpError(Response({"status": "429"}), b"{}")
        else:
            request.execute.return_value = _metadata_response("msg-1")
        return request

    service = _build_service(list_response=_list_response(["msg-1"]))
    service.users().messages().get.side_effect = flaky_get

    result = await _run_search(service, include_headers=True)

    assert "Subject: Example subject" in result
    assert "Headers: unavailable" not in result
    assert calls["count"] == 2


@pytest.mark.asyncio
async def test_missing_headers_use_placeholders():
    service = _build_service(
        list_response=_list_response(["msg-1"]),
        message_responses={
            ("msg-1", "metadata"): {"id": "msg-1", "payload": {"headers": []}},
        },
    )

    result = await _run_search(service, include_headers=True)

    assert "Subject: (no subject)" in result
    assert "From: (unknown sender)" in result
    assert "Date: (unknown date)" in result


@pytest.mark.asyncio
async def test_malformed_metadata_degrades_per_row(monkeypatch):
    import gmail.gmail_tools as gmail_tools

    monkeypatch.setattr(gmail_tools, "GMAIL_REQUEST_DELAY", 0)
    service = _build_service(
        list_response=_list_response(["msg-1"]),
        message_responses={
            ("msg-1", "metadata"): {"id": "msg-1", "payload": None},
        },
    )

    result = await _run_search(service, include_headers=True)

    assert "Subject: (no subject)" in result
    assert "From: (unknown sender)" in result
    assert "Date: (unknown date)" in result
    assert "Message ID: msg-1" in result


@pytest.mark.asyncio
async def test_unexpected_enrichment_failure_preserves_search_results(monkeypatch):
    import gmail.gmail_tools as gmail_tools

    async def fail_enrichment(service, message_ids):
        raise RuntimeError("unexpected enrichment failure")

    monkeypatch.setattr(gmail_tools, "_fetch_search_result_headers", fail_enrichment)
    service = _build_service(list_response=_list_response(["msg-1"]))

    result = await _run_search(service, include_headers=True)

    assert "Headers: unavailable (metadata fetch failed)" in result
    assert "Message ID: msg-1" in result
    assert "Thread ID: thread-msg-1" in result


@pytest.mark.asyncio
async def test_pagination_preserved_with_include_headers():
    service = _build_service(
        list_response=_list_response(["msg-1"], next_page_token="tok-123"),
        message_responses={
            ("msg-1", "metadata"): _metadata_response("msg-1"),
        },
    )

    result = await _run_search(service, include_headers=True, page_token="tok-000")

    assert "page_token='tok-123'" in result
    assert "Subject: Example subject" in result
    list_kwargs = service.users.return_value.messages.return_value.list.call_args.kwargs
    assert list_kwargs["pageToken"] == "tok-000"


@pytest.mark.asyncio
async def test_batch_failure_falls_back_to_sequential(monkeypatch):
    import gmail.gmail_tools as gmail_tools

    monkeypatch.setattr(gmail_tools, "GMAIL_REQUEST_DELAY", 0)

    def _broken_batch(callback):
        raise RuntimeError("batch endpoint unavailable")

    service = _build_service(
        list_response=_list_response(["msg-1"]),
        message_responses={
            ("msg-1", "metadata"): {
                **_metadata_response("msg-1"),
                "labelIds": ["DRAFT"],
            },
        },
        batch_factory=_broken_batch,
    )

    result = await _run_search(service, include_headers=True)

    assert "Subject: Example subject" in result
    assert "From: sender@example.com" in result
    assert "Labels: DRAFT\n" in result


@pytest.mark.asyncio
async def test_include_headers_lists_labels_so_drafts_are_told_from_sent_mail():
    draft = _metadata_response("m1")
    draft["labelIds"] = ["DRAFT"]
    sent = _metadata_response("m2")
    sent["labelIds"] = ["SENT", "INBOX"]
    service = _build_service(
        list_response=_list_response(["m1", "m2"]),
        message_responses={("m1", "metadata"): draft, ("m2", "metadata"): sent},
    )

    result = await _run_search(service, include_headers=True)

    assert "Labels: DRAFT\n" in result
    assert "Labels: SENT, INBOX\n" in result


@pytest.mark.asyncio
async def test_include_headers_without_label_ids_adds_no_labels_line():
    service = _build_service(
        list_response=_list_response(["m1"]),
        message_responses={("m1", "metadata"): _metadata_response("m1")},
    )

    result = await _run_search(service, include_headers=True)

    assert "Subject: Example subject" in result
    assert "Labels:" not in result


@pytest.mark.asyncio
async def test_agent_discovery_and_explicit_bulk_on_the_same_500_matches(monkeypatch):
    """Replay the sent-mail sampling caller with synthetic IDs and identical inputs."""
    import gmail.gmail_tools as gmail_tools

    monkeypatch.setattr(gmail_tools, "GMAIL_REQUEST_DELAY", 0)
    ids = [f"synthetic-{index}" for index in range(500)]
    results = _list_response(ids, next_page_token="next-fixture-page")

    def mailbox():
        return _build_service(list_response=results, message_responses={
            (mid, "metadata"): {**_metadata_response(mid), "labelIds": ["SENT"]}
            for mid in ids
        })

    search = _unwrap(search_gmail_messages)
    request = dict(query="in:sent after:2020/01/01 before:2020/02/01",
                   user_google_email="user@example.com", page_size=500)
    old = mailbox()
    await search(service=old, include_headers=True, **request)
    assert old.executed == [("list", 500)] + [("metadata", mid) for mid in ids]
    assert len(old.created_batches) == 50

    service = mailbox()
    discovered = await search(service=service, **request)
    assert service.executed == [("list", 500)]
    assert not service.created_batches
    listed = re.findall(r"^  \d+\. Message ID: (.+)$", discovered, re.M)
    assert listed == ids
    assert "next-fixture-page" in discovered
    chosen = [listed[i] for i in (411, 13, 288, 5, 190, 13)]
    detail = await _unwrap(get_gmail_messages_content_batch)(
        service=service, user_google_email=request["user_google_email"],
        message_ids=chosen, format="metadata",
    )
    assert service.executed == [("list", 500)] + [
        ("metadata", mid) for mid in dict.fromkeys(chosen)
    ]
    assert len(service.created_batches) == 1
    assert detail.count("Labels: SENT") == len(chosen)
    assert [mid for mid in re.findall(r"#all/(synthetic-\d+)", detail)] == chosen

    # Fresh clients see the intentional bulk mode. Old explicit callers still work.
    from core.server import server
    tool = next(t for t in await server.list_tools() if t.name == "search_gmail_messages")
    assert "bulk_headers" in tool.parameters["properties"]
    assert "include_headers" not in tool.parameters["properties"]
    explicit = mailbox()
    await search(service=explicit, bulk_headers=True, **request)
    assert explicit.executed == old.executed
