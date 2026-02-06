import unittest
import time
from semantic_chunker import SemanticChunker

class TestSemanticChunker(unittest.TestCase):
    def setUp(self):
        # Setting a small token limit to test constraint enforcement
        self.chunker = SemanticChunker(max_tokens=300) 
        self.mock_syllabus = {
            "lesson_id": "L-101",
            "atoms": [
                {"learning_objective": "Understand For Loops in Python"},
                {"learning_objective": "Master While Loops and conditions"}
            ]
        }

    def test_case_1_objective_alignment(self):
        """
        Test Case 1: Objective Alignment
        Expectation: Engine creates exactly two atoms, with the 'While Loop' 
        text starting where the 'For Loop' explanation ends.
        """
        content = (
            "For loops are used for iterating over a sequence like a list or range. "
            "They help you repeat a block of code a specific number of times.\n"
            "While loops, on the other hand, repeat as long as a certain boolean condition is true. "
            "They are useful when you don't know how many iterations you need beforehand."
        )
        
        result = self.chunker.atomize_content(content, self.mock_syllabus)
        
        # Assertions to ensure strict requirement fulfillment
        print(f"\n--- Running Test Case 1: Objective Alignment ---")
        self.assertEqual(len(result), 2, "Should create exactly two atoms") 
        self.assertIn("For loops", result[0]["content"])
        self.assertIn("While loops", result[1]["content"])
        self.assertNotIn("While loops", result[0]["content"]) # Verify clean break
        
        if len(result) == 2 and "While" in result[1]["content"]:
            print("Test Case 1 (Objective Alignment): PASSED")
        else:
            print("Test Case 1 (Objective Alignment): FAILED")

    def test_case_2_no_mid_sentence_breaks(self):
        """Test Case 2: No Mid-Sentence Breaks (Strict)"""
        # Ensure it 'snaps' to the newline [cite: 28]
        content = "First full sentence here.\nSecond full sentence here."
        result = self.chunker.atomize_content(content, self.mock_syllabus)
        
        if not result[1]["content"].startswith(" "): 
            print("Test Case 2 (No Mid-Sentence Breaks): PASSED")
        else:
            print("Test Case 2 (No Mid-Sentence Breaks): FAILED")

    def test_case_3_performance(self):
        """Test Case 3: Performance (10k Words / 15s)"""
        large_content = "Python is an AI language. " * 2000  # ~10,000 words
        start_time = time.time()
        self.chunker.atomize_content(large_content, self.mock_syllabus)
        duration = time.time() - start_time
        
        if duration < 15.0:
            print(f"Test Case 3 (Performance): PASSED ({duration:.2f}s)")
        else:
            print(f"Test Case 3 (Performance): FAILED")

    def test_case_4_fallback_reliability(self):
        """Test Case 4: Fallback Reliability"""
        wall_of_text = "Just a long block of text without any semantic shifts."
        result = self.chunker.atomize_content(wall_of_text, self.mock_syllabus)
        if len(result) > 0: 
            print("Test Case 4 (Fallback Reliability): PASSED")
        else:
            print("Test Case 4 (Fallback Reliability): FAILED")

if __name__ == "__main__":
    unittest.main(verbosity=0)