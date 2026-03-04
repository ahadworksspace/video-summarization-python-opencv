import cv2
import os


def detect_motion(video_path):

    # ensure output folder
    os.makedirs("outputs", exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = 640, 360

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    # OUTPUT VIDEO (always recording)
    out = cv2.VideoWriter(
        "outputs/motion_summary.mp4",
        fourcc,
        fps,
        (width, height)
    )

    mog2 = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=40,
        detectShadows=True
    )

    frame_number = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1

        frame = cv2.resize(frame, (width, height))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        mask = mog2.apply(gray)

        # remove shadows
        mask[mask == 127] = 0

        mask = cv2.medianBlur(mask, 5)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            if cv2.contourArea(contour) < 120:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # ✅ ALWAYS SAVE FRAME
        out.write(frame)

        cv2.imshow("Motion Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    out.release()

    cv2.destroyAllWindows()