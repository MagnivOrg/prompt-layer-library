import asyncio
import ast
import sys
import unittest
from unittest.mock import MagicMock, AsyncMock


class _FakeBoto3:
    def __init__(self):
        self.calls = []
        self.mock_client = MagicMock()
        self.mock_client.converse.return_value = {"ok": True}

    def client(self, service, **kwargs):
        self.calls.append((service, kwargs))
        return self.mock_client


class _FakeAsyncClientCtx:
    def __init__(self, mock_client):
        self.mock_client = mock_client

    async def __aenter__(self):
        return self.mock_client

    async def __aexit__(self, *args):
        return False


class _FakeAioboto3:
    def __init__(self):
        self.calls = []
        self.mock_client = MagicMock()
        self.mock_client.converse = AsyncMock(return_value={"ok": True})

    def Session(self):
        outer = self
        class _Sess:
            def client(self, service, **kwargs):
                outer.calls.append((service, kwargs))
                return _FakeAsyncClientCtx(outer.mock_client)
        return _Sess()


def _load_bedrock_funcs():
    src = open("promptlayer/utils.py").read()
    tree = ast.parse(src)
    wanted = {"amazon_bedrock_request", "aamazon_bedrock_request"}
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in wanted]
    mod = ast.Module(body=nodes, type_ignores=[])
    ns = {
        "GetPromptTemplateResponse": dict,
        "_get_cached_client": lambda key, factory: factory(),
    }
    exec(compile(mod, "promptlayer/utils.py", "exec"), ns)
    return ns["amazon_bedrock_request"], ns["aamazon_bedrock_request"]


class TestBedrockCredentialsAndRegion(unittest.TestCase):
    def test_sync_omits_hardcoded_region_when_not_provided(self):
        fn, _ = _load_bedrock_funcs()
        fake = _FakeBoto3()
        sys.modules["boto3"] = fake
        try:
            res = fn({}, {}, {"modelId": "anthropic.claude-3-5-sonnet", "messages": []})
            self.assertEqual(res, {"ok": True})
            self.assertEqual(fake.calls, [("bedrock-runtime", {})])
        finally:
            sys.modules.pop("boto3", None)

    def test_sync_passes_explicit_region_and_credentials(self):
        fn, _ = _load_bedrock_funcs()
        fake = _FakeBoto3()
        sys.modules["boto3"] = fake
        try:
            fn({}, {}, {
                "aws_region": "eu-west-1",
                "aws_access_key": "AKIA_TEST",
                "aws_secret_key": "SECRET_TEST",
                "aws_session_token": "TOK_TEST",
                "modelId": "m",
            })
            self.assertEqual(fake.calls, [("bedrock-runtime", {
                "aws_access_key_id": "AKIA_TEST",
                "aws_secret_access_key": "SECRET_TEST",
                "aws_session_token": "TOK_TEST",
                "region_name": "eu-west-1",
            })])
        finally:
            sys.modules.pop("boto3", None)

    def test_async_omits_hardcoded_region_when_not_provided(self):
        _, afn = _load_bedrock_funcs()
        fake = _FakeAioboto3()
        sys.modules["aioboto3"] = fake
        try:
            res = asyncio.run(afn({}, {}, {"modelId": "m", "messages": []}))
            self.assertEqual(res, {"ok": True})
            self.assertEqual(fake.calls, [("bedrock-runtime", {})])
        finally:
            sys.modules.pop("aioboto3", None)


if __name__ == "__main__":
    unittest.main()
