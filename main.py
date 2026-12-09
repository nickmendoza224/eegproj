# main.py — run with:  python main.py [file or folder]
# Finds EEG files, loads each one, prints a summary.
#
# Imports:
#   sys        — built-in; sys.argv holds the words typed in the terminal
#   Path       — built-in (pathlib); represents a file or folder location
#   DATA_DIR   — eeg_io/loaders.py; default folder when no path is typed
#   find_files — eeg_io/loaders.py; lists every .edf/.h5 file in a folder
#   load_any   — eeg_io/loaders.py; opens one file and returns a Recording

import sys
from pathlib import Path
from eeg_io.loaders import DATA_DIR, find_files, load_any


def main():
    # Step 1: what to load
    # Typed a path? use it. Otherwise use the default folder.
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR

    # One file -> list of that file. Folder -> every .edf/.h5 inside.
    files = [target] if target.is_file() else find_files(target)

    # Step 2: load and describe each file
    for path in files:
        rec = load_any(path)    # .edf -> load_edf, .h5 -> load_h5; returns a Recording
        print(rec.summary())    # one-line description (defined in recording.py)


# Run main() only when this file is run directly, not when imported.
if __name__ == "__main__":
    main()