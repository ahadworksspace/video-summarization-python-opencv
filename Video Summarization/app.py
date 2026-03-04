from flask import Flask, render_template, request, send_file
import os
import cv2

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ---------------- MOTION SUMMARIZATION ----------------
def summarize_video(video_path):

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = 640, 360

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    output_path = os.path.join(OUTPUT_FOLDER, "summary.avi")

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    mog2 = cv2.createBackgroundSubtractorMOG2()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (width, height))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray,(5,5),0)

        mask = mog2.apply(gray)
        mask[mask == 127] = 0

        contours,_ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        motion_detected = False

        for c in contours:
            if cv2.contourArea(c) < 120:
                continue

            motion_detected = True
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        # save only motion frames
        if motion_detected:
            out.write(frame)

    cap.release()
    out.release()

    return output_path


# ---------------- ROUTES ----------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    file = request.files["video"]

    video_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(video_path)

    result_video = summarize_video(video_path)

    return send_file(result_video, as_attachment=True)


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)