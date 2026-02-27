from flask import Flask, render_template, request, redirect, flash, Response, session, url_for, jsonify
from utils.face_utils import (
    register_employee,
    recognize_frame,
    load_known_faces,
    delete_employee
)
import cv2
import threading
import time

app = Flask(__name__)
app.secret_key = "visionguard_secret_key"

# --- GLOBAL STATES ---
camera = None
camera_running = False
latest_frame = None
known_encodings = []
known_ids = []
id_name_map = {}

@app.after_request
def add_header(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# --- BACKGROUND CAMERA WORKER ---
def camera_worker():
    global camera, camera_running, latest_frame
    while True:
        if camera_running and camera is not None:
            success, frame = camera.read()
            if success:
                latest_frame = frame
            else:
                time.sleep(0.01)
        else:
            time.sleep(0.1)

threading.Thread(target=camera_worker, daemon=True).start()

# --- ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_camera')
def start_camera():
    global camera, camera_running, known_encodings, known_ids, id_name_map
    if not camera_running:
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera_running = True
        known_encodings, known_ids, id_name_map = load_known_faces()
    return redirect(url_for('index'))

@app.route('/stop_camera')
def stop_camera():
    global camera, camera_running, latest_frame
    if camera_running and camera is not None:
        camera.release()
        camera_running = False
        latest_frame = None
    return redirect(url_for('index'))

@app.route('/video_feed')
def video_feed():
    def generate():
        global latest_frame, camera_running
        while camera_running:
            if latest_frame is None:
                continue
            # Streaming the raw feed (No AI processing here to keep it 100% smooth)
            ret, buffer = cv2.imencode('.jpg', latest_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- MANUAL SCAN TRIGGER ---
@app.route('/scan_now')
def scan_now():
    global latest_frame, known_encodings, known_ids, id_name_map
    if latest_frame is None:
        return jsonify({"status": "error", "message": "Camera not active"})

    # Analyze the specific frame present at the moment of the click
    frame = latest_frame.copy()
    _, name = recognize_frame(frame, known_encodings, known_ids, id_name_map)

    if name and name != "Unknown":
        return jsonify({"status": "success", "name": name})
    else:
        return jsonify({"status": "fail", "name": "Unknown User"})

# --- REGISTRATION & ADMIN ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    global camera, camera_running
    if not camera_running:
        camera = cv2.VideoCapture(0)
        camera_running = True
    if request.method == 'POST':
        status = register_employee(camera, request.form['emp_id'], request.form['name'])
        flash(status)
        if camera: camera.release()
        camera_running = False
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/register_feed')
def register_feed():
    # This just reuses the same logic as video_feed
    return redirect(url_for('video_feed'))

@app.route('/stop_register_camera')
def stop_register_camera():
    return redirect(url_for('stop_camera'))


@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        if request.form['username'] == "admin" and request.form['password'] == "1234":
            session['admin'] = True
            return redirect(url_for('employees'))
        flash("Invalid Credentials")
    return render_template('admin_login.html')

@app.route('/employees')
def employees():
    if not session.get('admin'): return redirect(url_for('admin_login'))
    _, _, data = load_known_faces()
    return render_template('employees.html', employees=data)

@app.route('/delete/<emp_id>')
def delete(emp_id):
    if session.get('admin'): flash(delete_employee(emp_id))
    return redirect(url_for('employees'))

@app.route('/logout')
def logout():
    session.pop('admin', None)  # Clears the admin login state
    session.clear()             # Extra safety
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, threaded=True)