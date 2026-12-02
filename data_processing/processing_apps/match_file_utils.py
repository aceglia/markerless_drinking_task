import os


def find_matching_db3_files(folder, match_name="file_match.txt"):
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Match-file folder does not exist: {folder}")

    match_name = match_name.replace("*", "").strip()
    if not match_name:
        raise ValueError("The match-file name must include at least one non-wildcard character.")
    match_files = []
    db3_files = []
    seen_files = set()

    for current_folder, _, filenames in os.walk(folder):
        for filename in filenames:
            if match_name not in filename:
                continue

            match_path = os.path.join(current_folder, filename)
            match_files.append(match_path)
            with open(match_path, "r", encoding="utf-8-sig") as file:
                for line in file:
                    if "RGBD File Name:" not in line:
                        continue

                    reference = line.split("RGBD File Name:", 1)[1].strip()
                    extension_index = reference.lower().find(".db3")
                    if extension_index < 0:
                        continue
                    reference = reference[: extension_index + len(".db3")].strip().strip("\"'")
                    db3_path = (
                        reference
                        if os.path.isabs(reference)
                        else os.path.join(current_folder, reference)
                    )
                    db3_path = os.path.normpath(db3_path)
                    normalized_path = os.path.normcase(db3_path)
                    if normalized_path not in seen_files:
                        seen_files.add(normalized_path)
                        db3_files.append(db3_path)

    return db3_files, match_files
