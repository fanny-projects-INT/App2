import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mcp.types as types
from fastapi.testclient import TestClient

from backend import lab_mcp
from backend.main import create_app
from backend.mcp_tokens import TokenStore
from dashboard.auth import AUTH_VERSION, password_record

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _rpc(method, params=None, id_=1):
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}


class TokenStoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.users = root / "users.json"
        self.users.write_text(json.dumps({"version": AUTH_VERSION, "users": {"alice": {**password_record("a-long-test-password"), "role": "user"}}}), encoding="utf-8")
        self.store = TokenStore(root / "tokens.json", self.users)

    def tearDown(self):
        self.folder.cleanup()

    def test_token_is_verified_then_revoked_and_only_its_hash_is_stored(self):
        created = self.store.create("alice", "laptop")
        self.assertEqual(self.store.verify(created["token"]), "alice")
        self.assertNotIn(created["token"], self.store.path.read_text(encoding="utf-8"))
        self.assertIsNone(self.store.verify(created["token"] + "x"))
        self.assertTrue(self.store.revoke("alice", created["id"]))
        self.assertIsNone(self.store.verify(created["token"]))

    def test_disabled_or_removed_account_loses_access(self):
        token = self.store.create("alice")["token"]
        data = json.loads(self.users.read_text(encoding="utf-8"))
        data["users"]["alice"]["disabled"] = True
        self.users.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(self.store.verify(token))

    def test_users_only_see_and_revoke_their_own_tokens(self):
        mine = self.store.create("alice")
        self.store.create("bob")
        self.assertEqual([t["id"] for t in self.store.list("alice")], [mine["id"]])
        self.assertFalse(self.store.revoke("bob", mine["id"]))


class McpEndpointTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = TokenStore(Path(self.folder.name) / "tokens.json")
        self.token = self.store.create("local-dev")["token"]

        async def echo(args):
            return {"content": [{"type": "text", "text": f"echo {args.get('query')}"}]}

        tool = types.Tool(name="search_code", description="test", input_schema={"type": "object", "properties": {"query": {"type": "string"}}})
        self.catalog = patch.object(lab_mcp, "_catalog", return_value=({"search_code": echo}, [tool]))
        self.catalog.start()

    def tearDown(self):
        self.catalog.stop()
        self.folder.cleanup()

    def test_requires_a_valid_token(self):
        with TestClient(create_app(mcp_tokens=self.store)) as client:
            self.assertEqual(client.post("/mcp", json=_rpc("tools/list"), headers=HEADERS).status_code, 401)
            bad = {**HEADERS, "Authorization": "Bearer clab_wrong"}
            self.assertEqual(client.post("/mcp", json=_rpc("tools/list"), headers=bad).status_code, 401)

    def test_lists_and_calls_tools_with_a_token(self):
        auth = {**HEADERS, "Authorization": f"Bearer {self.token}"}
        with TestClient(create_app(mcp_tokens=self.store)) as client:
            init = client.post("/mcp", headers=auth, json=_rpc("initialize", {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}))
            self.assertEqual(init.status_code, 200, init.text)
            listed = client.post("/mcp", headers=auth, json=_rpc("tools/list", id_=2)).json()
            self.assertEqual([t["name"] for t in listed["result"]["tools"]], ["search_code"])
            called = client.post("/mcp", headers=auth, json=_rpc("tools/call", {"name": "search_code", "arguments": {"query": "bouts"}}, 3)).json()
            self.assertEqual(called["result"]["content"][0]["text"], "echo bouts")

    def test_token_api_is_per_user(self):
        with TestClient(create_app(mcp_tokens=self.store)) as client:
            created = client.post("/api/mcp/tokens", json={"label": "pc"}).json()
            self.assertTrue(created["token"].startswith("clab_"))
            ids = [t["id"] for t in client.get("/api/mcp/tokens").json()["tokens"]]
            self.assertIn(created["id"], ids)
            self.assertNotIn("token", client.get("/api/mcp/tokens").json()["tokens"][0])
            self.assertEqual(client.post(f"/api/mcp/tokens/{created['id']}/revoke").status_code, 200)


class FigureTests(unittest.TestCase):
    def test_png_lines_become_images_and_leave_the_text(self):
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 20).decode()
        text, images = lab_mcp._images(f"n=3\nPNG_FIGURE:{png}\nPNG_FIGURE:bm90IGEgcG5n\ndone")
        self.assertEqual(len(images), 1)
        self.assertNotIn(png, text)
        self.assertIn("n=3", text)
        self.assertIn("not a PNG", text)


if __name__ == "__main__":
    unittest.main()
