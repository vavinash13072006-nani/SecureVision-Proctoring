from flask import Flask, render_template, Response, jsonify
import cv2
from waitress import serve

app = Flask(__name__)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

# Global status
detection_status = {
    "monitor": "Active",
    "face": "Face Detected",
    "alert": "No suspicious activity"
}

def generate_frames():

    global detection_status

    while True:

        success, frame = camera.read()

        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60,60)
        )

        color = (0,255,0)

        # No face
        if len(faces) == 0:

            detection_status["face"] = "No Face Detected"

            detection_status["alert"] = "Candidate not visible"

            color = (0,0,255)

        # Multiple faces
        elif len(faces) > 1:

            detection_status["face"] = "Multiple Faces Detected"

            detection_status["alert"] = "Multiple people detected"

            color = (0,165,255)

        # Single face
        else:

            detection_status["face"] = "Face Detected"

            detection_status["alert"] = "No suspicious activity"

        for (x,y,w,h) in faces:

            cv2.rectangle(
                frame,
                (x,y),
                (x+w,y+h),
                color,
                2
            )

        cv2.putText(
            frame,
            detection_status["face"],
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )

@app.route("/")
def index():

    return render_template("index.html")

@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route("/status")
def status():

    return jsonify(detection_status)

if __name__ == "__main__":

    print("Server running at: http://127.0.0.1:5000")

    serve(app, host="127.0.0.1", port=5000)