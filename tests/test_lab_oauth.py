import base64
import hashlib
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import mcp.types as types
from fastapi.testclient import TestClient

from backend import lab_mcp
from backend.lab_oauth import LabOAuthProvider
from backend.main import create_app
from backend.mcp_tokens import TokenStore
from dashboard.auth import AUTH_VERSION, password_record

CALLBACK = "https://claude.ai/api/mcp/auth_callback"
PASSWORD = "a-long-test-password"
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


class OAuthFlowTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.users = root / "users.json"
        self._write_users(disabled=False)
        self.oauth = LabOAuthProvider(root / "oauth.json", self.users, public_url="http://localhost")
        tokens = TokenStore(root / "tokens.json", self.users)

        async def echo(args):
            return {"content": [{"type": "text", "text": "pong"}]}

        tool = types.Tool(name="ping", description="t", input_schema={"type": "object", "properties": {}})
        self.catalog = patch.object(lab_mcp, "_catalog", return_value=({"ping": echo}, [tool]))
        self.catalog.start()
        self.client = TestClient(create_app(auth_users_file=self.users, mcp_tokens=tokens, mcp_oauth=self.oauth),
                                 follow_redirects=False)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.catalog.stop()
        self.folder.cleanup()

    def _write_users(self, disabled):
        record = {**password_record(PASSWORD), "role": "user", "disabled": disabled}
        self.users.write_text(json.dumps({"version": AUTH_VERSION, "users": {"alice": record}}), encoding="utf-8")

    def _register(self, redirect=CALLBACK):
        return self.client.post("/register", json={"redirect_uris": [redirect], "client_name": "Claude",
                                                    "token_endpoint_auth_method": "none",
                                                    "grant_types": ["authorization_code", "refresh_token"],
                                                    "response_types": ["code"]})

    def _sign_in(self, client_id, password=PASSWORD, action="allow"):
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        start = self.client.get("/authorize", params={"response_type": "code", "client_id": client_id, "redirect_uri": CALLBACK,
                                                      "code_challenge": challenge, "code_challenge_method": "S256", "state": "xyz"})
        self.assertEqual(start.status_code, 302, start.text)
        request_id = parse_qs(urlparse(start.headers["location"]).query)["request"][0]
        page = self.client.get("/oauth/login", params={"request": request_id})
        self.assertIn("Connect Claude to the Cazettes lab", page.text)
        self.assertEqual(page.headers["x-frame-options"], "DENY")
        done = self.client.post("/oauth/login", data={"request": request_id, "username": "alice", "password": password, "action": action})
        return done, verifier

    def _tokens(self, client_id):
        done, verifier = self._sign_in(client_id)
        self.assertEqual(done.status_code, 302, done.text)
        query = parse_qs(urlparse(done.headers["location"]).query)
        self.assertTrue(done.headers["location"].startswith(CALLBACK))
        self.assertEqual(query["state"], ["xyz"])
        token = self.client.post("/token", data={"grant_type": "authorization_code", "code": query["code"][0], "client_id": client_id,
                                                 "redirect_uri": CALLBACK, "code_verifier": verifier})
        self.assertEqual(token.status_code, 200, token.text)
        return token.json(), query["code"][0], verifier

    def _call_mcp(self, access):
        headers = {**MCP_HEADERS, "Authorization": f"Bearer {access}"}
        return self.client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                                               "params": {"name": "ping", "arguments": {}}})

    def test_discovery_points_clients_to_the_sign_in(self):
        unauthorized = self.client.post("/mcp", json={}, headers=MCP_HEADERS)
        self.assertEqual(unauthorized.status_code, 401)
        self.assertIn("resource_metadata=", unauthorized.headers["www-authenticate"])
        resource = self.client.get("/.well-known/oauth-protected-resource/mcp").json()
        self.assertEqual(resource["authorization_servers"], ["http://localhost/"])
        server = self.client.get("/.well-known/oauth-authorization-server").json()
        self.assertTrue(server["registration_endpoint"].endswith("/register"))
        self.assertIn("S256", server["code_challenge_methods_supported"])

    def test_full_flow_then_refresh_then_disconnect(self):
        client_id = self._register().json()["client_id"]
        tokens, code, verifier = self._tokens(client_id)
        self.assertEqual(self._call_mcp(tokens["access_token"]).json()["result"]["content"][0]["text"], "pong")
        # A code works once.
        again = self.client.post("/token", data={"grant_type": "authorization_code", "code": code, "client_id": client_id,
                                                 "redirect_uri": CALLBACK, "code_verifier": verifier})
        self.assertEqual(again.status_code, 400)
        refreshed = self.client.post("/token", data={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"], "client_id": client_id})
        self.assertEqual(refreshed.status_code, 200, refreshed.text)
        reused = self.client.post("/token", data={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"], "client_id": client_id})
        self.assertEqual(reused.status_code, 400)
        self.assertEqual(self._call_mcp(refreshed.json()["access_token"]).status_code, 200)
        self.assertEqual([c["id"] for c in self.oauth.connections("alice")], [client_id])
        self.assertTrue(self.oauth.disconnect("alice", client_id))
        self.assertEqual(self._call_mcp(refreshed.json()["access_token"]).status_code, 401)
        stored = Path(self.oauth.path).read_text(encoding="utf-8")
        self.assertNotIn(refreshed.json()["access_token"], stored)

    def test_disabled_account_loses_access(self):
        client_id = self._register().json()["client_id"]
        tokens, _, _ = self._tokens(client_id)
        self._write_users(disabled=True)
        self.assertEqual(self._call_mcp(tokens["access_token"]).status_code, 401)

    def test_wrong_password_and_cancel(self):
        client_id = self._register().json()["client_id"]
        wrong, _ = self._sign_in(client_id, password="nope-nope-nope")
        self.assertEqual(wrong.status_code, 401)
        self.assertIn("Identifiants incorrects", wrong.text)
        cancelled, _ = self._sign_in(client_id, action="deny")
        self.assertIn("error=access_denied", cancelled.headers["location"])

    def test_enter_key_signs_in_instead_of_cancelling(self):
        client_id = self._register().json()["client_id"]
        start = self.client.get("/authorize", params={"response_type": "code", "client_id": client_id, "redirect_uri": CALLBACK,
                                                      "code_challenge": "x" * 43, "code_challenge_method": "S256", "state": "xyz"})
        request_id = parse_qs(urlparse(start.headers["location"]).query)["request"][0]
        page = self.client.get("/oauth/login", params={"request": request_id}).text
        # Enter submits with the form's first submit button: it must be Allow.
        self.assertLess(page.index('value="allow"'), page.index('value="deny"'))
        done = self.client.post("/oauth/login", data={"request": request_id, "username": "alice", "password": PASSWORD})
        self.assertEqual(done.status_code, 302, done.text)
        query = parse_qs(urlparse(done.headers["location"]).query)
        self.assertIn("code", query)
        self.assertNotIn("error", query)

    def test_foreign_redirect_is_refused(self):
        self.assertEqual(self._register("https://evil.example/callback").status_code, 400)
        self.assertEqual(self._register("http://127.0.0.1:4567/callback").status_code, 201)


if __name__ == "__main__":
    unittest.main()
