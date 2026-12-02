import os
import tempfile
import unittest

from data_processing.processing_apps.match_file_utils import find_matching_db3_files


class MatchFileUtilsTests(unittest.TestCase):
    def test_recursively_loads_and_deduplicates_db3_references(self):
        with tempfile.TemporaryDirectory() as folder:
            trial_folder = os.path.join(folder, "trial")
            os.makedirs(trial_folder)
            first_match = os.path.join(trial_folder, "a_file_match.txt")
            second_match = os.path.join(trial_folder, "b_file_match.txt")
            expected_recording = os.path.join(trial_folder, "recording.db3")

            for match_path in (first_match, second_match):
                with open(match_path, "w", encoding="utf-8") as file:
                    file.write("RGBD File Name: recording.db3\n")

            db3_files, match_files = find_matching_db3_files(folder, "*_file_match.txt")

        self.assertEqual(db3_files, [expected_recording])
        self.assertCountEqual(match_files, [first_match, second_match])

    def test_skips_match_lines_without_db3_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            match_path = os.path.join(folder, "file_match.txt")
            with open(match_path, "w", encoding="utf-8") as file:
                file.write("RGBD File Name: missing-extension\n")

            db3_files, match_files = find_matching_db3_files(folder)

        self.assertEqual(db3_files, [])
        self.assertEqual(match_files, [match_path])

    def test_rejects_match_name_containing_only_wildcards(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "non-wildcard"):
                find_matching_db3_files(folder, "***")


if __name__ == "__main__":
    unittest.main()
