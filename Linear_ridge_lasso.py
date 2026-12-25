import csv

with open("MW.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.reader(f))

cols = "l" * len(rows[0])
print(f"\\begin{{tabular}}{{{cols}}}")
print("\\hline")
print(" & ".join(rows[0]) + " \\\\")
print("\\hline")
for row in rows[1:]:
    print(" & ".join(row) + " \\\\")
print("\\hline")
print("\\end{tabular}")
