import ast
import unittest
from pathlib import Path


class AgentIntegrationTests(unittest.TestCase):
    def test_global_navigation_exposes_agent_view(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        assignments = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"VIEW_OPTIONS", "VIEW_LABELS"}
        }
        self.assertIn("Agent", assignments["VIEW_OPTIONS"])
        self.assertNotIn("Chatbot", assignments["VIEW_OPTIONS"])
        self.assertEqual(assignments["VIEW_LABELS"]["Agent"], "Agent")

    def test_agent_view_never_embeds_or_logs_api_key(self):
        source = (
            Path(__file__).resolve().parents[1] / "dashboard" / "agent_view.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("print(", source)
        self.assertNotIn("OPENAI_API_KEY =", source)


if __name__ == "__main__":
    unittest.main()
