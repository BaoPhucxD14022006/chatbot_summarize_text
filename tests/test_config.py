"""Unit tests for config module."""

import unittest
from config import BASE_DIR, Config, Prompt, PROMPT_PATH, load_prompts


class TestConfig(unittest.TestCase):
    """Test configuration loading and defaults."""

    def test_paths_exist(self):
        self.assertTrue(BASE_DIR.exists())
        self.assertTrue(PROMPT_PATH.exists())

    def test_load_prompts(self):
        prompts = load_prompts(PROMPT_PATH)
        self.assertIn("summarize_single_prompt", prompts)
        self.assertIn("summarize_total_prompt", prompts)
        self.assertIn("retrieve_prompt", prompts)

    def test_prompt_class(self):
        self.assertTrue(len(Prompt.SUMMARIZE_SINGLE_PROMPT) > 0)
        self.assertTrue(len(Prompt.SUMMARIZE_TOTAL_PROMPT) > 0)
        self.assertTrue(len(Prompt.RETRIEVE_PROMPT) > 0)
        self.assertIn("{chunk_text}", Prompt.SUMMARIZE_SINGLE_PROMPT)
        self.assertIn("{final_text}", Prompt.SUMMARIZE_TOTAL_PROMPT)
        self.assertIn("{context}", Prompt.RETRIEVE_PROMPT)
        self.assertIn("{question}", Prompt.RETRIEVE_PROMPT)

    def test_config_defaults(self):
        self.assertEqual(Config.QDRANT_COLLECTION_NAME, "user_docs")
        self.assertEqual(Config.VECTOR_SIZE, 2048)
        self.assertEqual(Config.CHUNK_BREAKPOINT_THRESHOLD, 0.85)

    def test_agent_config_subagents(self):
        from config import AgentConfig

        self.assertIsNotNone(AgentConfig.ROUTER_MODEL)
        self.assertIsNotNone(AgentConfig.REWRITER_MODEL)
        self.assertIsNotNone(AgentConfig.GATE1_MODEL)
        self.assertIsNotNone(AgentConfig.GENERATOR_MODEL)
        self.assertIsNotNone(AgentConfig.GATE2_MODEL)
        self.assertIsNotNone(AgentConfig.REVISER_MODEL)
        # Verify Generator and Gate 2 Verifier default to different models to prevent self-preference bias
        self.assertNotEqual(
            AgentConfig.GENERATOR_MODEL,
            AgentConfig.GATE2_MODEL,
            "AgentConfig.GENERATOR_MODEL and GATE2_MODEL must default to different models to eliminate bias!"
        )


if __name__ == "__main__":
    unittest.main()

