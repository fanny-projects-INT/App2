import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dashboard.auth import (
    AuthenticatedUser,
    load_users,
    password_record,
    save_user,
    verify_credentials,
)
from dashboard.streamlit_views import require_authentication


class AuthenticationTests(unittest.TestCase):
    def test_passwords_are_hashed_and_credentials_are_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "users.json"
            save_user("Alice", "a-long-test-password", role="admin", path=path)
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("a-long-test-password", raw)
            user = verify_credentials("alice", "a-long-test-password", path=path)
            self.assertEqual(user.username, "alice")
            self.assertEqual(user.role, "admin")
            self.assertIsNone(verify_credentials("alice", "wrong-password", path=path))

    def test_rejects_short_passwords(self):
        with self.assertRaises(ValueError):
            password_record("short")

    def test_disabled_user_cannot_sign_in(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "users.json"
            save_user("bob", "another-long-password", path=path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["users"]["bob"]["disabled"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(verify_credentials("bob", "another-long-password", path=path))
            self.assertIn("bob", load_users(path))

    def test_local_development_bypass_is_explicit(self):
        with patch.dict(os.environ, {"APP_AUTH_BYPASS": "1"}):
            user = require_authentication()
        self.assertEqual(user, AuthenticatedUser("local-dev", "admin"))


if __name__ == "__main__":
    unittest.main()
