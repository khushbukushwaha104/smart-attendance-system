import csv, os, sqlite3
con = sqlite3.connect(os.environ.get("DB_PATH", "attendance.db"))
rows = con.execute("SELECT a.roll, s.name, a.subject, a.day, a.time, a.distance FROM attendance a JOIN students s USING(roll)")
with open("attendance.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Roll", "Name", "Subject", "Date", "Time", "Distance (m)"])
    w.writerows(rows)
print("Saved attendance.csv")
