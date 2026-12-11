# library for reading CHB-MIT seizure summary files such as .txt and maps the seizures
import re


def read_summary(path):
    seizures = {}      # file name -> list of (start, end) in seconds
    current = None     # what file is currently being read


# Going through one line at a time and removing spaces
    for line in open(path):     
        line = line.strip()
        #A new file selection starts
        if line.startswith("File Name:"):
            current = line.split(":", 1)[1].strip()
            seizures[current] = []    # LATTER IN LOOP seizures[current].append((start, end))

        m = re.match(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", line)
        if m:
            start = int(m.group(1))

        m = re.match(r"Seizure\s*\d*\s*End Time:\s*(\d+)", line)
        if m:
            seizures[current].append((start, int(m.group(1))))

    return seizures


#Example of what it reads from a CHB-MIT seizure summary file
#File Name: chb01_02.edf
# File Start Time: 12:42:57
# File End Time: 13:42:57
# Number of Seizures in File: 0

# File Name: chb01_03.edf
# File Start Time: 13:43:04
# File End Time: 14:43:04
# Number of Seizures in File: 1
# Seizure Start Time: 2996 seconds
# Seizure End Time: 3036 seconds

#What it returns
# {
#     "chb01_02.edf": [],
#     "chb01_03.edf": [(2996, 3036)]
# }