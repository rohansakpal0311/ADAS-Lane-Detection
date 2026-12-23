
import cv2
import numpy as np
import os


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.1), height),
        (int(width * 0.9), height),
        (int(width * 0.5), int(height * 0.6))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# LANE LINE DETECTION
# ==========================================

def detect_lane_lines(roi):

    return cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=30,
        maxLineGap=100
    )


# ==========================================
# AVERAGE LANE LINES
# ==========================================

def average_lane_lines(frame, lines):

    left_lines = []
    right_lines = []

    height, width, _ = frame.shape

    if lines is None:
        return None

    for line in lines:

        x1, y1, x2, y2 = np.asarray(line).reshape(-1)[:4]

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        intercept = y1 - slope * x1

        if abs(slope) < 0.5:
            continue

        length = np.sqrt(
            (x2 - x1) ** 2 + (y2 - y1) ** 2
        )

        if slope < 0:
            left_lines.append((slope, intercept, length))

        else:
            right_lines.append((slope, intercept, length))

    lane_lines = []

    for group in [left_lines, right_lines]:

        if not group:
            lane_lines.append(None)
            continue

        weights = np.array([item[2] for item in group])

        slope = np.average(
            [item[0] for item in group],
            weights=weights
        )

        intercept = np.average(
            [item[1] for item in group],
            weights=weights
        )

        y1 = height - 1
        y2 = int(height * 0.6)

        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)

        lane_lines.append((x1, y1, x2, y2))

    return lane_lines


# ==========================================
# VEHICLE POSITION ESTIMATION
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center

    left_x = left_line[0]
    right_x = right_line[0]

    lane_center = (left_x + right_x) // 2

    offset = vehicle_center - lane_center

    return offset, lane_center


# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE LINES AND WARNING
# ==========================================

def draw_lane_lines(frame, lane_lines, offset, lane_center, warning):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is not None:

        for line in lane_lines:

            if line is None:
                continue

            x1, y1, x2, y2 = line

            cv2.line(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                8
            )

    # Vehicle center line
    cv2.line(
        output,
        (vehicle_center, height),
        (vehicle_center, int(height * 0.6)),
        (255, 0, 0),
        2
    )

    # Lane offset
    if offset is not None:

        cv2.circle(
            output,
            (lane_center, height - 1),
            8,
            (0, 0, 255),
            -1
        )

        offset_text = f"Lane Offset: {offset} pixels"

    else:

        offset_text = "Lane Offset: Unavailable"

    cv2.putText(
        output,
        offset_text,
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Warning color
    warning_color = (
        (0, 0, 255)
        if warning.startswith("WARNING")
        else (0, 255, 0)
        if warning.startswith("NORMAL")
        else (0, 165, 255)
    )

    cv2.putText(
        output,
        warning,
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        warning_color,
        2
    )

    return output


# ==========================================
# PROCESS EACH VIDEO FRAME
# ==========================================

def process_frame(frame):

    # Grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Gaussian Blur
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Canny Edge Detection
    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    # Region of Interest
    roi = region_of_interest(edges)

    # Detect lane lines
    lines = detect_lane_lines(roi)

    # Average lane lines
    lane_lines = average_lane_lines(
        frame,
        lines
    )

    # Calculate vehicle position
    offset, lane_center = calculate_vehicle_position(
        frame,
        lane_lines
    )

    # Check lane departure
    warning = check_lane_departure(offset)

    # Draw results
    output = draw_lane_lines(
        frame,
        lane_lines,
        offset,
        lane_center,
        warning
    )

    return output, roi, offset, warning


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    # Open input video
    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    # Create output folder if it does not exist
    os.makedirs("output", exist_ok=True)

    # Video properties
    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid input video properties.")
        video.release()
        return

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():

        print("Error: Cannot create output video.")
        video.release()
        return

    print("----------------------------------")
    print("ADAS LANE DETECTION SYSTEM")
    print("----------------------------------")
    print("Lane Departure Warning Started")
    print("Press Q to exit.")
    print("Processing video...")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            # Process frame
            output, roi, offset, warning = process_frame(frame)

            # Save processed frame
            out.write(output)

            # Display processed video
            cv2.imshow(
                "ADAS Lane Departure Warning",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            # Exit using Q
            if cv2.waitKey(1) & 0xFF == ord('q'):

                print("Processing stopped by user.")
                break

    finally:

        # Release resources
        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
