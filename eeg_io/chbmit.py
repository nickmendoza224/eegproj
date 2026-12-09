##Dunder 
import re


def read_summary(path):
    seizures = {}      # file name -> list of (start, end) in seconds
    current = None

    for line in open(path):
        line = line.strip()

        if line.startswith("File Name:"):
            current = line.split(":", 1)[1].strip()
            seizures[current] = []

        m = re.match(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", line)
        if m:
            start = int(m.group(1))

        m = re.match(r"Seizure\s*\d*\s*End Time:\s*(\d+)", line)
        if m:
            seizures[current].append((start, int(m.group(1))))

    return seizures