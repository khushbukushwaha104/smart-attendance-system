# Smart Attendance System

A Flask web app that reduces proxy attendance. A student scans a time-limited QR code, shares location, blinks at the camera, and is marked present only if the face matches their registered face.

## Features
- Registration allowed only for students on a college list (`students.csv`: ID, name, department)
- Live face at registration is matched with the official photo in `photos/<ID>.jpg`
- Expiring QR code per subject (HMAC token, 60 seconds)
- Location check using the Haversine distance
- Blink detection (MediaPipe) before face verification (OpenCV YuNet and SFace)
- SQLite database: one attendance record per student, subject and day
- CSV export for reporting

## Tech stack
Python, Flask, OpenCV, MediaPipe, SQLite, HTML, JavaScript

## Setup
1. `pip install -r requirements.txt`
2. `python download_models.py`
3. Copy `students.example.csv` to `students.csv` and list your students
4. Create a `photos` folder with one clear photo per student, named by ID (for example `101.jpg`)
5. Edit `config.py` (classroom location, radius, subjects)
6. `python app.py`
7. Register at `https://127.0.0.1:5000`, show the QR at `https://127.0.0.1:5000/qr`
8. Students scan the QR on their phones (same Wi-Fi) and mark attendance
9. `python export_csv.py` creates `attendance.csv`

The app uses a self-signed certificate, so the browser shows a warning. Camera and location need HTTPS.

## How it works
1. Registration: ID, name and department are checked against `students.csv`, then the live face must match the official photo. Only the face embedding is stored.
2. Attendance: QR token, registered ID, distance, blink and face match are checked in order.
3. A unique database constraint blocks duplicate entries.

## Limitations
- A video of a blinking person may pass the blink check
- GPS can be faked and is weak indoors
- No teacher login; the QR page is open to anyone on the network
- Not load-tested with a large class
- Face data is sensitive: get consent, restrict access and never upload real photos or databases to a public repository

## Note
Built with AI assistance (Claude). I tested and can explain the features above.
