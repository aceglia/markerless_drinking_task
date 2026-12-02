import os
import tempfile
import unittest

from data_processing.processing_apps.match_file_utils import (
    deduplicate_paths_by_filename,
    find_matching_db3_files,
)


class MatchFileUtilsTests(unittest.TestCase):
    def test_recursively_loads_and_deduplicates_db3_references(self):
        with tempfile.TemporaryDirectory() as folder:
            trial_folder = os.path.join(folder, "trial")
            os.makedirs(trial_folder)
            duplicate_trial_folder = os.path.join(folder, "trial_copy")
            os.makedirs(duplicate_trial_folder)
            first_match = os.path.join(trial_folder, "a_file_match.txt")
            second_match = os.path.join(trial_folder, "b_file_match.txt")
            third_match = os.path.join(duplicate_trial_folder, "c_file_match.txt")

            for match_path in (first_match, second_match):
                with open(match_path, "w", encoding="utf-8") as file:
                    file.write("RGBD File Name: recording.db3\n")
            with open(third_match, "w", encoding="utf-8") as file:
                file.write("RGBD File Name: RECORDING.DB3\n")

            db3_files, match_files = find_matching_db3_files(folder, "*_file_match.txt")

        self.assertEqual(len(db3_files), 1)
        self.assertEqual(os.path.basename(db3_files[0]).casefold(), "recording.db3")
        self.assertCountEqual(match_files, [first_match, second_match, third_match])

    def test_deduplicates_different_paths_with_same_filename(self):
        paths = [
            os.path.join("first", "trial.c3d"),
            os.path.join("second", "TRIAL.C3D"),
            os.path.join("second", "other.c3d"),
        ]

        unique_paths, duplicates = deduplicate_paths_by_filename(paths)

        self.assertEqual(unique_paths, [paths[0], paths[2]])
        self.assertEqual(duplicates, [paths[1]])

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
