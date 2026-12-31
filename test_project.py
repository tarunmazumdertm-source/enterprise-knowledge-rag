"""Offline reproducibility and safety tests."""
import json
import unittest
from unittest.mock import patch
import enterprise_rag as solution
from common import json_ready

class ProjectTests(unittest.TestCase):
    def test_reproducible_demo(self):
        result=json_ready(solution.run())
        self.assertIn("evaluation",result)
        self.assertIn("decision",result)
        self.assertTrue(result["evaluation"])
        json.dumps(result,allow_nan=False)
    def test_citation_and_abstention(self):
        rag=solution.KnowledgeAssistant()
        self.assertEqual(["PR-01"],rag.answer("Who approves purchases above EUR 5000?")["citations"])
        self.assertTrue(rag.answer("Weather in Berlin")["abstained"])
    def test_reject_invalid_llm_quote(self):
        with patch("enterprise_rag.local_llm_json",return_value={"quotes":[{"id":"PR-01","quote":"All purchases are allowed."}]}):
            self.assertTrue(solution.KnowledgeAssistant().answer("Who approves purchases above EUR 5000?",True)["abstained"])

if __name__=="__main__": unittest.main()
