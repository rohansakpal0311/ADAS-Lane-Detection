
import cv2
import numpy as np
import os
import time


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

# Relative lane departure threshold
LANE_DEPARTURE_PERCENT = 10

# Approximate pixel-to-metre scale assumptions for curvature demos.
# Calibrate these values for the actual camera before interpreting metres.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 700

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"

ROI_TOP_RATIO = 0.60
POLY_DEGREE = 2

# Separate smoothing for each lane
LEFT_SMOOTHING_ALPHA = 0.10
RIGHT_SMOOTHING_ALPHA = 0.30

MAX_MISSING_FRAMES = 8

previous_left_fit = None
previous_right_fit = None

left_missing_frames = 0
right_missing_frames = 0


# ==========================================
# RESET TRACKING
# ==========================================

def reset_lane_tracking():

    global previous_left_fit
    global previous_right_fit
    global left_missing_frames
    global right_missing_frames

    previous_left_fit = None
    previous_right_fit = None

    left_missing_frames = 0
    right_missing_frames = 0


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.50), int(height * ROI_TOP_RATIO))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# DETECT LANE POINTS
# ==========================================

def detect_lane_points(roi):

    height, width = roi.shape

    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=120
    )

    left_points = []
    right_points = []

    if lines is None:
        return left_points, right_points

    for line in lines:

        x1, y1, x2, y2 = line.reshape(-1)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.35:
            continue

        # Left lane candidates
        if slope < 0 and x1 < width * 0.65:

            left_points.extend([
                (x1, y1),
                (x2, y2)
            ])

        # Right lane candidates
        elif slope > 0 and x1 > width * 0.35:

            right_points.extend([
                (x1, y1),
                (x2, y2)
            ])

    return left_points, right_points


# ==========================================
# POLYNOMIAL LANE FITTING
# ==========================================


def fit_lane_polynomial(points, height, width):

    if len(points) < 4:
        return None

    points = np.array(points, dtype=np.float64)

    x = points[:, 0]
    y = points[:, 1]

    try:

        coefficients = np.polyfit(
            y,
            x,
            POLY_DEGREE
        )

        y_values = np.linspace(
            int(height * ROI_TOP_RATIO),
            height - 1,
            30
        )

        x_values = np.polyval(
            coefficients,
            y_values
        )

        if not np.all(np.isfinite(x_values)):
            return None

        # Reject estimates far outside the actual frame
        if (
            np.any(x_values < -0.2 * width)
            or np.any(x_values > 1.2 * width)
        ):
            return None

        return coefficients

    except (ValueError, np.linalg.LinAlgError):

        return None


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

def smooth_lane(current_fit, previous_fit, alpha):

    if current_fit is None:
        return previous_fit

    if previous_fit is None:
        return current_fit.copy()

    return (
        alpha * current_fit
        + (1 - alpha) * previous_fit
    )


# ==========================================
# UPDATE LANE TRACKING
# ==========================================

def update_lane_tracking(left_fit, right_fit):

    global previous_left_fit
    global previous_right_fit

    global left_missing_frames
    global right_missing_frames

    # LEFT LANE - stronger smoothing
    if left_fit is not None:

        previous_left_fit = smooth_lane(
            left_fit,
            previous_left_fit,
            LEFT_SMOOTHING_ALPHA
        )

        left_missing_frames = 0

    else:

        left_missing_frames += 1

        if left_missing_frames > MAX_MISSING_FRAMES:
            previous_left_fit = None

    # RIGHT LANE - normal smoothing
    if right_fit is not None:

        previous_right_fit = smooth_lane(
            right_fit,
            previous_right_fit,
            RIGHT_SMOOTHING_ALPHA
        )

        right_missing_frames = 0

    else:

        right_missing_frames += 1

        if right_missing_frames > MAX_MISSING_FRAMES:
            previous_right_fit = None

    return previous_left_fit, previous_right_fit


# ==========================================
# ESTIMATE LANE BOUNDARIES
# ==========================================

def estimate_lane_lines(frame, left_fit, right_fit):

    height, width, _ = frame.shape

    lane_lines = []

    for fit in [left_fit, right_fit]:

        if fit is None:

            lane_lines.append(None)
            continue

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_RATIO)

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(np.clip(x_bottom, 0, width - 1))
        x_top = int(np.clip(x_top, 0, width - 1))

        lane_lines.append((
            x_bottom,
            y_bottom,
            x_top,
            y_top
        ))

    return lane_lines


# ==========================================
# VEHICLE POSITION AND LANE OFFSET
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center, None

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center, None

    left_x = left_line[0]
    right_x = right_line[0]

    lane_width = right_x - left_x

    if lane_width <= 0:
        return None, vehicle_center, None

    lane_center = (left_x + right_x) // 2

    # Positive means vehicle center is right of lane center.
    offset = vehicle_center - lane_center

    # Relative offset as percentage of lane width.
    offset_percentage = (offset / lane_width) * 100

    return offset, lane_center, offset_percentage


def calculate_lane_curvature(left_fit, right_fit, height):

    if left_fit is None or right_fit is None:
        return None, None, None

    try:

        y_eval = height - 1

        # Convert polynomial coefficients to metre scale
        plot_y = np.linspace(0, height - 1, height)

        left_x = np.polyval(left_fit, plot_y)
        right_x = np.polyval(right_fit, plot_y)

        left_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            left_x * XM_PER_PIX,
            2
        )

        right_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            right_x * XM_PER_PIX,
            2
        )

        y_eval_m = y_eval * YM_PER_PIX

        # Calculate left curvature
        left_curverad = (
            (1 + (2 * left_fit_m[0] * y_eval_m
                  + left_fit_m[1]) ** 2) ** 1.5
            / abs(2 * left_fit_m[0])
            if abs(left_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Calculate right curvature
        right_curverad = (
            (1 + (2 * right_fit_m[0] * y_eval_m
                  + right_fit_m[1]) ** 2) ** 1.5
            / abs(2 * right_fit_m[0])
            if abs(right_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Average road curvature
        curvature = (left_curverad + right_curverad) / 2

        # Classify road curvature
        if curvature >= 1000:
            road_type = "STRAIGHT ROAD"

        elif curvature >= 300:
            road_type = "MODERATE CURVE"

        else:
            road_type = "SHARP CURVE"

        return left_curverad, right_curverad, road_type

    except (ValueError, TypeError, np.linalg.LinAlgError):

        return None, None, None



# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset, offset_percentage=None):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    # Use relative offset when both lane boundaries are available.
    if offset_percentage is not None:

        if offset_percentage > LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE RIGHT OF LANE"

        elif offset_percentage < -LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE LEFT OF LANE"

        else:
            return "NORMAL: VEHICLE CENTRED"

    # Fallback for existing unit tests.
    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE CURVES
# ==========================================

def draw_lane_curves(output, left_fit, right_fit):

    height, width, _ = output.shape

    y_values = np.linspace(
        int(height * ROI_TOP_RATIO),
        height - 1,
        50
    )

    for fit in [left_fit, right_fit]:

        if fit is None:
            continue

        x_values = np.polyval(
            fit,
            y_values
        )

        points = []

        for x, y in zip(x_values, y_values):

            x = int(np.clip(x, 0, width - 1))
            y = int(y)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            output,
            [points],
            False,
            (0, 255, 0),
            5
        )


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_lane_lines(
    frame,
    left_fit,
    right_fit,
    offset,
    lane_center,
    warning
):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    draw_lane_curves(
        output,
        left_fit,
        right_fit
    )

    cv2.line(
        output,
        (vehicle_center, height - 1),
        (vehicle_center, int(height * ROI_TOP_RATIO)),
        (255, 0, 0),
        2
    )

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

    if warning.startswith("WARNING"):
        warning_color = (0, 0, 255)

    elif warning.startswith("NORMAL"):
        warning_color = (0, 255, 0)

    else:
        warning_color = (0, 165, 255)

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
# PROCESS FRAME
# ==========================================


def process_frame(frame):

    start_time = time.perf_counter()

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    roi = region_of_interest(edges)

    left_points, right_points = detect_lane_points(roi)

    # Fit lane polynomials using actual frame dimensions
    left_fit = fit_lane_polynomial(
        left_points,
        height,
        width
    )

    right_fit = fit_lane_polynomial(
        right_points,
        height,
        width
    )

    left_fit, right_fit = update_lane_tracking(
        left_fit,
        right_fit
    )

    lane_lines = estimate_lane_lines(
        frame,
        left_fit,
        right_fit
    )

    # Calculate road curvature
    left_curvature, right_curvature, road_type = (
    calculate_lane_curvature(
        left_fit,
        right_fit,
        height
    )
)

    offset, lane_center, offset_percentage = calculate_vehicle_position(
        frame,
        lane_lines
    )

    warning = check_lane_departure(
        offset,
        offset_percentage
    )

    output = draw_lane_lines(
        frame,
        left_fit,
        right_fit,
        offset,
        lane_center,
        warning
    )

    # Display curvature information on the processed frame.
    if road_type is not None:
        cv2.putText(
            output,
            f"Road: {road_type}",
            (30, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if left_curvature is not None and right_curvature is not None:
        # Avoid displaying infinity as a numeric radius.
        if np.isfinite(left_curvature) and np.isfinite(right_curvature):
            average_curvature = (left_curvature + right_curvature) / 2
            curvature_text = f"Curvature: {average_curvature:.1f} m"
        else:
            curvature_text = "Curvature: very large / nearly straight"

        cv2.putText(
            output,
            curvature_text,
            (30, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if offset_percentage is not None:

        cv2.putText(
            output,
            f"Relative Offset: {offset_percentage:.1f}%",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    processing_time = time.perf_counter() - start_time

    fps = (
        1.0 / processing_time
        if processing_time > 0
        else 0
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return output, roi, offset, warning


# ==========================================
# MAIN
# ==========================================

def main():

    reset_lane_tracking()

    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    os.makedirs("output", exist_ok=True)

    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid video properties.")
        video.release()
        return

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
    print("Polynomial Lane Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            output, roi, offset, warning = process_frame(frame)

            out.write(output)

            cv2.imshow(
                "ADAS Lane Detection",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


if __name__ == "__main__":

    main()

import cv2
import numpy as np
import os
import time


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

# Relative lane departure threshold
LANE_DEPARTURE_PERCENT = 10

# Approximate pixel-to-metre scale assumptions for curvature demos.
# Calibrate these values for the actual camera before interpreting metres.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 700

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"

ROI_TOP_RATIO = 0.60
POLY_DEGREE = 2

# Separate smoothing for each lane
LEFT_SMOOTHING_ALPHA = 0.10
RIGHT_SMOOTHING_ALPHA = 0.30

MAX_MISSING_FRAMES = 8

previous_left_fit = None
previous_right_fit = None

left_missing_frames = 0
right_missing_frames = 0


# ==========================================
# RESET TRACKING
# ==========================================

def reset_lane_tracking():

    global previous_left_fit
    global previous_right_fit
    global left_missing_frames
    global right_missing_frames

    previous_left_fit = None
    previous_right_fit = None

    left_missing_frames = 0
    right_missing_frames = 0


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.50), int(height * ROI_TOP_RATIO))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# DETECT LANE POINTS
# ==========================================

def detect_lane_points(roi):

    height, width = roi.shape

    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=120
    )

    left_points = []
    right_points = []

    if lines is None:
        return left_points, right_points

    for line in lines:

        x1, y1, x2, y2 = line.reshape(-1)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.35:
            continue

        # Left lane candidates
        if slope < 0 and x1 < width * 0.65:

            left_points.extend([
                (x1, y1),
                (x2, y2)
            ])

        # Right lane candidates
        elif slope > 0 and x1 > width * 0.35:

            right_points.extend([
                (x1, y1),
                (x2, y2)
            ])

    return left_points, right_points


# ==========================================
# POLYNOMIAL LANE FITTING
# ==========================================


def fit_lane_polynomial(points, height, width):

    if len(points) < 4:
        return None

    points = np.array(points, dtype=np.float64)

    x = points[:, 0]
    y = points[:, 1]

    try:

        coefficients = np.polyfit(
            y,
            x,
            POLY_DEGREE
        )

        y_values = np.linspace(
            int(height * ROI_TOP_RATIO),
            height - 1,
            30
        )

        x_values = np.polyval(
            coefficients,
            y_values
        )

        if not np.all(np.isfinite(x_values)):
            return None

        # Reject estimates far outside the actual frame
        if (
            np.any(x_values < -0.2 * width)
            or np.any(x_values > 1.2 * width)
        ):
            return None

        return coefficients

    except (ValueError, np.linalg.LinAlgError):

        return None


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

def smooth_lane(current_fit, previous_fit, alpha):

    if current_fit is None:
        return previous_fit

    if previous_fit is None:
        return current_fit.copy()

    return (
        alpha * current_fit
        + (1 - alpha) * previous_fit
    )


# ==========================================
# UPDATE LANE TRACKING
# ==========================================

def update_lane_tracking(left_fit, right_fit):

    global previous_left_fit
    global previous_right_fit

    global left_missing_frames
    global right_missing_frames

    # LEFT LANE - stronger smoothing
    if left_fit is not None:

        previous_left_fit = smooth_lane(
            left_fit,
            previous_left_fit,
            LEFT_SMOOTHING_ALPHA
        )

        left_missing_frames = 0

    else:

        left_missing_frames += 1

        if left_missing_frames > MAX_MISSING_FRAMES:
            previous_left_fit = None

    # RIGHT LANE - normal smoothing
    if right_fit is not None:

        previous_right_fit = smooth_lane(
            right_fit,
            previous_right_fit,
            RIGHT_SMOOTHING_ALPHA
        )

        right_missing_frames = 0

    else:

        right_missing_frames += 1

        if right_missing_frames > MAX_MISSING_FRAMES:
            previous_right_fit = None

    return previous_left_fit, previous_right_fit


# ==========================================
# ESTIMATE LANE BOUNDARIES
# ==========================================

def estimate_lane_lines(frame, left_fit, right_fit):

    height, width, _ = frame.shape

    lane_lines = []

    for fit in [left_fit, right_fit]:

        if fit is None:

            lane_lines.append(None)
            continue

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_RATIO)

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(np.clip(x_bottom, 0, width - 1))
        x_top = int(np.clip(x_top, 0, width - 1))

        lane_lines.append((
            x_bottom,
            y_bottom,
            x_top,
            y_top
        ))

    return lane_lines


# ==========================================
# VEHICLE POSITION AND LANE OFFSET
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center, None

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center, None

    left_x = left_line[0]
    right_x = right_line[0]

    lane_width = right_x - left_x

    if lane_width <= 0:
        return None, vehicle_center, None

    lane_center = (left_x + right_x) // 2

    # Positive means vehicle center is right of lane center.
    offset = vehicle_center - lane_center

    # Relative offset as percentage of lane width.
    offset_percentage = (offset / lane_width) * 100

    return offset, lane_center, offset_percentage


def calculate_lane_curvature(left_fit, right_fit, height):

    if left_fit is None or right_fit is None:
        return None, None, None

    try:

        y_eval = height - 1

        # Convert polynomial coefficients to metre scale
        plot_y = np.linspace(0, height - 1, height)

        left_x = np.polyval(left_fit, plot_y)
        right_x = np.polyval(right_fit, plot_y)

        left_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            left_x * XM_PER_PIX,
            2
        )

        right_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            right_x * XM_PER_PIX,
            2
        )

        y_eval_m = y_eval * YM_PER_PIX

        # Calculate left curvature
        left_curverad = (
            (1 + (2 * left_fit_m[0] * y_eval_m
                  + left_fit_m[1]) ** 2) ** 1.5
            / abs(2 * left_fit_m[0])
            if abs(left_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Calculate right curvature
        right_curverad = (
            (1 + (2 * right_fit_m[0] * y_eval_m
                  + right_fit_m[1]) ** 2) ** 1.5
            / abs(2 * right_fit_m[0])
            if abs(right_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Average road curvature
        curvature = (left_curverad + right_curverad) / 2

        # Classify road curvature
        if curvature >= 1000:
            road_type = "STRAIGHT ROAD"

        elif curvature >= 300:
            road_type = "MODERATE CURVE"

        else:
            road_type = "SHARP CURVE"

        return left_curverad, right_curverad, road_type

    except (ValueError, TypeError, np.linalg.LinAlgError):

        return None, None, None



# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset, offset_percentage=None):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    # Use relative offset when both lane boundaries are available.
    if offset_percentage is not None:

        if offset_percentage > LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE RIGHT OF LANE"

        elif offset_percentage < -LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE LEFT OF LANE"

        else:
            return "NORMAL: VEHICLE CENTRED"

    # Fallback for existing unit tests.
    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE CURVES
# ==========================================

def draw_lane_curves(output, left_fit, right_fit):

    height, width, _ = output.shape

    y_values = np.linspace(
        int(height * ROI_TOP_RATIO),
        height - 1,
        50
    )

    for fit in [left_fit, right_fit]:

        if fit is None:
            continue

        x_values = np.polyval(
            fit,
            y_values
        )

        points = []

        for x, y in zip(x_values, y_values):

            x = int(np.clip(x, 0, width - 1))
            y = int(y)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            output,
            [points],
            False,
            (0, 255, 0),
            5
        )


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_lane_lines(
    frame,
    left_fit,
    right_fit,
    offset,
    lane_center,
    warning
):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    draw_lane_curves(
        output,
        left_fit,
        right_fit
    )

    cv2.line(
        output,
        (vehicle_center, height - 1),
        (vehicle_center, int(height * ROI_TOP_RATIO)),
        (255, 0, 0),
        2
    )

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

    if warning.startswith("WARNING"):
        warning_color = (0, 0, 255)

    elif warning.startswith("NORMAL"):
        warning_color = (0, 255, 0)

    else:
        warning_color = (0, 165, 255)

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
# PROCESS FRAME
# ==========================================


def process_frame(frame):

    start_time = time.perf_counter()

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    roi = region_of_interest(edges)

    left_points, right_points = detect_lane_points(roi)

    # Fit lane polynomials using actual frame dimensions
    left_fit = fit_lane_polynomial(
        left_points,
        height,
        width
    )

    right_fit = fit_lane_polynomial(
        right_points,
        height,
        width
    )

    left_fit, right_fit = update_lane_tracking(
        left_fit,
        right_fit
    )

    lane_lines = estimate_lane_lines(
        frame,
        left_fit,
        right_fit
    )

    # Calculate road curvature
    left_curvature, right_curvature, road_type = (
    calculate_lane_curvature(
        left_fit,
        right_fit,
        height
    )
)

    offset, lane_center, offset_percentage = calculate_vehicle_position(
        frame,
        lane_lines
    )

    warning = check_lane_departure(
        offset,
        offset_percentage
    )

    output = draw_lane_lines(
        frame,
        left_fit,
        right_fit,
        offset,
        lane_center,
        warning
    )

    # Display curvature information on the processed frame.
    if road_type is not None:
        cv2.putText(
            output,
            f"Road: {road_type}",
            (30, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if left_curvature is not None and right_curvature is not None:
        # Avoid displaying infinity as a numeric radius.
        if np.isfinite(left_curvature) and np.isfinite(right_curvature):
            average_curvature = (left_curvature + right_curvature) / 2
            curvature_text = f"Curvature: {average_curvature:.1f} m"
        else:
            curvature_text = "Curvature: very large / nearly straight"

        cv2.putText(
            output,
            curvature_text,
            (30, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if offset_percentage is not None:

        cv2.putText(
            output,
            f"Relative Offset: {offset_percentage:.1f}%",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    processing_time = time.perf_counter() - start_time

    fps = (
        1.0 / processing_time
        if processing_time > 0
        else 0
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return output, roi, offset, warning


# ==========================================
# MAIN
# ==========================================

def main():

    reset_lane_tracking()

    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    os.makedirs("output", exist_ok=True)

    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid video properties.")
        video.release()
        return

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
    print("Polynomial Lane Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            output, roi, offset, warning = process_frame(frame)

            out.write(output)

            cv2.imshow(
                "ADAS Lane Detection",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


if __name__ == "__main__":

    main()

import cv2
import numpy as np
import os
import time


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

# Relative lane departure threshold
LANE_DEPARTURE_PERCENT = 10

# Approximate pixel-to-metre scale assumptions for curvature demos.
# Calibrate these values for the actual camera before interpreting metres.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 700

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"

ROI_TOP_RATIO = 0.60
POLY_DEGREE = 2

# Separate smoothing for each lane
LEFT_SMOOTHING_ALPHA = 0.10
RIGHT_SMOOTHING_ALPHA = 0.30

MAX_MISSING_FRAMES = 8

previous_left_fit = None
previous_right_fit = None

left_missing_frames = 0
right_missing_frames = 0


# ==========================================
# RESET TRACKING
# ==========================================

def reset_lane_tracking():

    global previous_left_fit
    global previous_right_fit
    global left_missing_frames
    global right_missing_frames

    previous_left_fit = None
    previous_right_fit = None

    left_missing_frames = 0
    right_missing_frames = 0


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.50), int(height * ROI_TOP_RATIO))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# DETECT LANE POINTS
# ==========================================

def detect_lane_points(roi):

    height, width = roi.shape

    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=120
    )

    left_points = []
    right_points = []

    if lines is None:
        return left_points, right_points

    for line in lines:

        x1, y1, x2, y2 = line.reshape(-1)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.35:
            continue

        # Left lane candidates
        if slope < 0 and x1 < width * 0.65:

            left_points.extend([
                (x1, y1),
                (x2, y2)
            ])

        # Right lane candidates
        elif slope > 0 and x1 > width * 0.35:

            right_points.extend([
                (x1, y1),
                (x2, y2)
            ])

    return left_points, right_points


# ==========================================
# POLYNOMIAL LANE FITTING
# ==========================================


def fit_lane_polynomial(points, height, width):

    if len(points) < 4:
        return None

    points = np.array(points, dtype=np.float64)

    x = points[:, 0]
    y = points[:, 1]

    try:

        coefficients = np.polyfit(
            y,
            x,
            POLY_DEGREE
        )

        y_values = np.linspace(
            int(height * ROI_TOP_RATIO),
            height - 1,
            30
        )

        x_values = np.polyval(
            coefficients,
            y_values
        )

        if not np.all(np.isfinite(x_values)):
            return None

        # Reject estimates far outside the actual frame
        if (
            np.any(x_values < -0.2 * width)
            or np.any(x_values > 1.2 * width)
        ):
            return None

        return coefficients

    except (ValueError, np.linalg.LinAlgError):

        return None


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

def smooth_lane(current_fit, previous_fit, alpha):

    if current_fit is None:
        return previous_fit

    if previous_fit is None:
        return current_fit.copy()

    return (
        alpha * current_fit
        + (1 - alpha) * previous_fit
    )


# ==========================================
# UPDATE LANE TRACKING
# ==========================================

def update_lane_tracking(left_fit, right_fit):

    global previous_left_fit
    global previous_right_fit

    global left_missing_frames
    global right_missing_frames

    # LEFT LANE - stronger smoothing
    if left_fit is not None:

        previous_left_fit = smooth_lane(
            left_fit,
            previous_left_fit,
            LEFT_SMOOTHING_ALPHA
        )

        left_missing_frames = 0

    else:

        left_missing_frames += 1

        if left_missing_frames > MAX_MISSING_FRAMES:
            previous_left_fit = None

    # RIGHT LANE - normal smoothing
    if right_fit is not None:

        previous_right_fit = smooth_lane(
            right_fit,
            previous_right_fit,
            RIGHT_SMOOTHING_ALPHA
        )

        right_missing_frames = 0

    else:

        right_missing_frames += 1

        if right_missing_frames > MAX_MISSING_FRAMES:
            previous_right_fit = None

    return previous_left_fit, previous_right_fit


# ==========================================
# ESTIMATE LANE BOUNDARIES
# ==========================================

def estimate_lane_lines(frame, left_fit, right_fit):

    height, width, _ = frame.shape

    lane_lines = []

    for fit in [left_fit, right_fit]:

        if fit is None:

            lane_lines.append(None)
            continue

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_RATIO)

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(np.clip(x_bottom, 0, width - 1))
        x_top = int(np.clip(x_top, 0, width - 1))

        lane_lines.append((
            x_bottom,
            y_bottom,
            x_top,
            y_top
        ))

    return lane_lines


# ==========================================
# VEHICLE POSITION AND LANE OFFSET
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center, None

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center, None

    left_x = left_line[0]
    right_x = right_line[0]

    lane_width = right_x - left_x

    if lane_width <= 0:
        return None, vehicle_center, None

    lane_center = (left_x + right_x) // 2

    # Positive means vehicle center is right of lane center.
    offset = vehicle_center - lane_center

    # Relative offset as percentage of lane width.
    offset_percentage = (offset / lane_width) * 100

    return offset, lane_center, offset_percentage


def calculate_lane_curvature(left_fit, right_fit, height):

    if left_fit is None or right_fit is None:
        return None, None, None

    try:

        y_eval = height - 1

        # Convert polynomial coefficients to metre scale
        plot_y = np.linspace(0, height - 1, height)

        left_x = np.polyval(left_fit, plot_y)
        right_x = np.polyval(right_fit, plot_y)

        left_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            left_x * XM_PER_PIX,
            2
        )

        right_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            right_x * XM_PER_PIX,
            2
        )

        y_eval_m = y_eval * YM_PER_PIX

        # Calculate left curvature
        left_curverad = (
            (1 + (2 * left_fit_m[0] * y_eval_m
                  + left_fit_m[1]) ** 2) ** 1.5
            / abs(2 * left_fit_m[0])
            if abs(left_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Calculate right curvature
        right_curverad = (
            (1 + (2 * right_fit_m[0] * y_eval_m
                  + right_fit_m[1]) ** 2) ** 1.5
            / abs(2 * right_fit_m[0])
            if abs(right_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Average road curvature
        curvature = (left_curverad + right_curverad) / 2

        # Classify road curvature
        if curvature >= 1000:
            road_type = "STRAIGHT ROAD"

        elif curvature >= 300:
            road_type = "MODERATE CURVE"

        else:
            road_type = "SHARP CURVE"

        return left_curverad, right_curverad, road_type

    except (ValueError, TypeError, np.linalg.LinAlgError):

        return None, None, None



# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset, offset_percentage=None):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    # Use relative offset when both lane boundaries are available.
    if offset_percentage is not None:

        if offset_percentage > LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE RIGHT OF LANE"

        elif offset_percentage < -LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE LEFT OF LANE"

        else:
            return "NORMAL: VEHICLE CENTRED"

    # Fallback for existing unit tests.
    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE CURVES
# ==========================================

def draw_lane_curves(output, left_fit, right_fit):

    height, width, _ = output.shape

    y_values = np.linspace(
        int(height * ROI_TOP_RATIO),
        height - 1,
        50
    )

    for fit in [left_fit, right_fit]:

        if fit is None:
            continue

        x_values = np.polyval(
            fit,
            y_values
        )

        points = []

        for x, y in zip(x_values, y_values):

            x = int(np.clip(x, 0, width - 1))
            y = int(y)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            output,
            [points],
            False,
            (0, 255, 0),
            5
        )


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_lane_lines(
    frame,
    left_fit,
    right_fit,
    offset,
    lane_center,
    warning
):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    draw_lane_curves(
        output,
        left_fit,
        right_fit
    )

    cv2.line(
        output,
        (vehicle_center, height - 1),
        (vehicle_center, int(height * ROI_TOP_RATIO)),
        (255, 0, 0),
        2
    )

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

    if warning.startswith("WARNING"):
        warning_color = (0, 0, 255)

    elif warning.startswith("NORMAL"):
        warning_color = (0, 255, 0)

    else:
        warning_color = (0, 165, 255)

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
# PROCESS FRAME
# ==========================================


def process_frame(frame):

    start_time = time.perf_counter()

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    roi = region_of_interest(edges)

    left_points, right_points = detect_lane_points(roi)

    # Fit lane polynomials using actual frame dimensions
    left_fit = fit_lane_polynomial(
        left_points,
        height,
        width
    )

    right_fit = fit_lane_polynomial(
        right_points,
        height,
        width
    )

    left_fit, right_fit = update_lane_tracking(
        left_fit,
        right_fit
    )

    lane_lines = estimate_lane_lines(
        frame,
        left_fit,
        right_fit
    )

    # Calculate road curvature
    left_curvature, right_curvature, road_type = (
    calculate_lane_curvature(
        left_fit,
        right_fit,
        height
    )
)

    offset, lane_center, offset_percentage = calculate_vehicle_position(
        frame,
        lane_lines
    )

    warning = check_lane_departure(
        offset,
        offset_percentage
    )

    output = draw_lane_lines(
        frame,
        left_fit,
        right_fit,
        offset,
        lane_center,
        warning
    )

    # Display curvature information on the processed frame.
    if road_type is not None:
        cv2.putText(
            output,
            f"Road: {road_type}",
            (30, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if left_curvature is not None and right_curvature is not None:
        # Avoid displaying infinity as a numeric radius.
        if np.isfinite(left_curvature) and np.isfinite(right_curvature):
            average_curvature = (left_curvature + right_curvature) / 2
            curvature_text = f"Curvature: {average_curvature:.1f} m"
        else:
            curvature_text = "Curvature: very large / nearly straight"

        cv2.putText(
            output,
            curvature_text,
            (30, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if offset_percentage is not None:

        cv2.putText(
            output,
            f"Relative Offset: {offset_percentage:.1f}%",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    processing_time = time.perf_counter() - start_time

    fps = (
        1.0 / processing_time
        if processing_time > 0
        else 0
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return output, roi, offset, warning


# ==========================================
# MAIN
# ==========================================

def main():

    reset_lane_tracking()

    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    os.makedirs("output", exist_ok=True)

    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid video properties.")
        video.release()
        return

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
    print("Polynomial Lane Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            output, roi, offset, warning = process_frame(frame)

            out.write(output)

            cv2.imshow(
                "ADAS Lane Detection",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


if __name__ == "__main__":

    main()

import cv2
import numpy as np
import os
import time


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

# Relative lane departure threshold
LANE_DEPARTURE_PERCENT = 10

# Approximate pixel-to-metre scale assumptions for curvature demos.
# Calibrate these values for the actual camera before interpreting metres.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 700

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"

ROI_TOP_RATIO = 0.60
POLY_DEGREE = 2

# Separate smoothing for each lane
LEFT_SMOOTHING_ALPHA = 0.10
RIGHT_SMOOTHING_ALPHA = 0.30

MAX_MISSING_FRAMES = 8

previous_left_fit = None
previous_right_fit = None

left_missing_frames = 0
right_missing_frames = 0


# ==========================================
# RESET TRACKING
# ==========================================

def reset_lane_tracking():

    global previous_left_fit
    global previous_right_fit
    global left_missing_frames
    global right_missing_frames

    previous_left_fit = None
    previous_right_fit = None

    left_missing_frames = 0
    right_missing_frames = 0


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.50), int(height * ROI_TOP_RATIO))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# DETECT LANE POINTS
# ==========================================

def detect_lane_points(roi):

    height, width = roi.shape

    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=120
    )

    left_points = []
    right_points = []

    if lines is None:
        return left_points, right_points

    for line in lines:

        x1, y1, x2, y2 = line.reshape(-1)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.35:
            continue

        # Left lane candidates
        if slope < 0 and x1 < width * 0.65:

            left_points.extend([
                (x1, y1),
                (x2, y2)
            ])

        # Right lane candidates
        elif slope > 0 and x1 > width * 0.35:

            right_points.extend([
                (x1, y1),
                (x2, y2)
            ])

    return left_points, right_points


# ==========================================
# POLYNOMIAL LANE FITTING
# ==========================================


def fit_lane_polynomial(points, height, width):

    if len(points) < 4:
        return None

    points = np.array(points, dtype=np.float64)

    x = points[:, 0]
    y = points[:, 1]

    try:

        coefficients = np.polyfit(
            y,
            x,
            POLY_DEGREE
        )

        y_values = np.linspace(
            int(height * ROI_TOP_RATIO),
            height - 1,
            30
        )

        x_values = np.polyval(
            coefficients,
            y_values
        )

        if not np.all(np.isfinite(x_values)):
            return None

        # Reject estimates far outside the actual frame
        if (
            np.any(x_values < -0.2 * width)
            or np.any(x_values > 1.2 * width)
        ):
            return None

        return coefficients

    except (ValueError, np.linalg.LinAlgError):

        return None


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

def smooth_lane(current_fit, previous_fit, alpha):

    if current_fit is None:
        return previous_fit

    if previous_fit is None:
        return current_fit.copy()

    return (
        alpha * current_fit
        + (1 - alpha) * previous_fit
    )


# ==========================================
# UPDATE LANE TRACKING
# ==========================================

def update_lane_tracking(left_fit, right_fit):

    global previous_left_fit
    global previous_right_fit

    global left_missing_frames
    global right_missing_frames

    # LEFT LANE - stronger smoothing
    if left_fit is not None:

        previous_left_fit = smooth_lane(
            left_fit,
            previous_left_fit,
            LEFT_SMOOTHING_ALPHA
        )

        left_missing_frames = 0

    else:

        left_missing_frames += 1

        if left_missing_frames > MAX_MISSING_FRAMES:
            previous_left_fit = None

    # RIGHT LANE - normal smoothing
    if right_fit is not None:

        previous_right_fit = smooth_lane(
            right_fit,
            previous_right_fit,
            RIGHT_SMOOTHING_ALPHA
        )

        right_missing_frames = 0

    else:

        right_missing_frames += 1

        if right_missing_frames > MAX_MISSING_FRAMES:
            previous_right_fit = None

    return previous_left_fit, previous_right_fit


# ==========================================
# ESTIMATE LANE BOUNDARIES
# ==========================================

def estimate_lane_lines(frame, left_fit, right_fit):

    height, width, _ = frame.shape

    lane_lines = []

    for fit in [left_fit, right_fit]:

        if fit is None:

            lane_lines.append(None)
            continue

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_RATIO)

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(np.clip(x_bottom, 0, width - 1))
        x_top = int(np.clip(x_top, 0, width - 1))

        lane_lines.append((
            x_bottom,
            y_bottom,
            x_top,
            y_top
        ))

    return lane_lines


# ==========================================
# VEHICLE POSITION AND LANE OFFSET
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center, None

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center, None

    left_x = left_line[0]
    right_x = right_line[0]

    lane_width = right_x - left_x

    if lane_width <= 0:
        return None, vehicle_center, None

    lane_center = (left_x + right_x) // 2

    # Positive means vehicle center is right of lane center.
    offset = vehicle_center - lane_center

    # Relative offset as percentage of lane width.
    offset_percentage = (offset / lane_width) * 100

    return offset, lane_center, offset_percentage


def calculate_lane_curvature(left_fit, right_fit, height):

    if left_fit is None or right_fit is None:
        return None, None, None

    try:

        y_eval = height - 1

        # Convert polynomial coefficients to metre scale
        plot_y = np.linspace(0, height - 1, height)

        left_x = np.polyval(left_fit, plot_y)
        right_x = np.polyval(right_fit, plot_y)

        left_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            left_x * XM_PER_PIX,
            2
        )

        right_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            right_x * XM_PER_PIX,
            2
        )

        y_eval_m = y_eval * YM_PER_PIX

        # Calculate left curvature
        left_curverad = (
            (1 + (2 * left_fit_m[0] * y_eval_m
                  + left_fit_m[1]) ** 2) ** 1.5
            / abs(2 * left_fit_m[0])
            if abs(left_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Calculate right curvature
        right_curverad = (
            (1 + (2 * right_fit_m[0] * y_eval_m
                  + right_fit_m[1]) ** 2) ** 1.5
            / abs(2 * right_fit_m[0])
            if abs(right_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Average road curvature
        curvature = (left_curverad + right_curverad) / 2

        # Classify road curvature
        if curvature >= 1000:
            road_type = "STRAIGHT ROAD"

        elif curvature >= 300:
            road_type = "MODERATE CURVE"

        else:
            road_type = "SHARP CURVE"

        return left_curverad, right_curverad, road_type

    except (ValueError, TypeError, np.linalg.LinAlgError):

        return None, None, None



# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset, offset_percentage=None):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    # Use relative offset when both lane boundaries are available.
    if offset_percentage is not None:

        if offset_percentage > LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE RIGHT OF LANE"

        elif offset_percentage < -LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE LEFT OF LANE"

        else:
            return "NORMAL: VEHICLE CENTRED"

    # Fallback for existing unit tests.
    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE CURVES
# ==========================================

def draw_lane_curves(output, left_fit, right_fit):

    height, width, _ = output.shape

    y_values = np.linspace(
        int(height * ROI_TOP_RATIO),
        height - 1,
        50
    )

    for fit in [left_fit, right_fit]:

        if fit is None:
            continue

        x_values = np.polyval(
            fit,
            y_values
        )

        points = []

        for x, y in zip(x_values, y_values):

            x = int(np.clip(x, 0, width - 1))
            y = int(y)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            output,
            [points],
            False,
            (0, 255, 0),
            5
        )


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_lane_lines(
    frame,
    left_fit,
    right_fit,
    offset,
    lane_center,
    warning
):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    draw_lane_curves(
        output,
        left_fit,
        right_fit
    )

    cv2.line(
        output,
        (vehicle_center, height - 1),
        (vehicle_center, int(height * ROI_TOP_RATIO)),
        (255, 0, 0),
        2
    )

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

    if warning.startswith("WARNING"):
        warning_color = (0, 0, 255)

    elif warning.startswith("NORMAL"):
        warning_color = (0, 255, 0)

    else:
        warning_color = (0, 165, 255)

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
# PROCESS FRAME
# ==========================================


def process_frame(frame):

    start_time = time.perf_counter()

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    roi = region_of_interest(edges)

    left_points, right_points = detect_lane_points(roi)

    # Fit lane polynomials using actual frame dimensions
    left_fit = fit_lane_polynomial(
        left_points,
        height,
        width
    )

    right_fit = fit_lane_polynomial(
        right_points,
        height,
        width
    )

    left_fit, right_fit = update_lane_tracking(
        left_fit,
        right_fit
    )

    lane_lines = estimate_lane_lines(
        frame,
        left_fit,
        right_fit
    )

    # Calculate road curvature
    left_curvature, right_curvature, road_type = (
    calculate_lane_curvature(
        left_fit,
        right_fit,
        height
    )
)

    offset, lane_center, offset_percentage = calculate_vehicle_position(
        frame,
        lane_lines
    )

    warning = check_lane_departure(
        offset,
        offset_percentage
    )

    output = draw_lane_lines(
        frame,
        left_fit,
        right_fit,
        offset,
        lane_center,
        warning
    )

    # Display curvature information on the processed frame.
    if road_type is not None:
        cv2.putText(
            output,
            f"Road: {road_type}",
            (30, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if left_curvature is not None and right_curvature is not None:
        # Avoid displaying infinity as a numeric radius.
        if np.isfinite(left_curvature) and np.isfinite(right_curvature):
            average_curvature = (left_curvature + right_curvature) / 2
            curvature_text = f"Curvature: {average_curvature:.1f} m"
        else:
            curvature_text = "Curvature: very large / nearly straight"

        cv2.putText(
            output,
            curvature_text,
            (30, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if offset_percentage is not None:

        cv2.putText(
            output,
            f"Relative Offset: {offset_percentage:.1f}%",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    processing_time = time.perf_counter() - start_time

    fps = (
        1.0 / processing_time
        if processing_time > 0
        else 0
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return output, roi, offset, warning


# ==========================================
# MAIN
# ==========================================

def main():

    reset_lane_tracking()

    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    os.makedirs("output", exist_ok=True)

    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid video properties.")
        video.release()
        return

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
    print("Polynomial Lane Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            output, roi, offset, warning = process_frame(frame)

            out.write(output)

            cv2.imshow(
                "ADAS Lane Detection",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


if __name__ == "__main__":

    main()

import cv2
import numpy as np
import os
import time


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

# Relative lane departure threshold
LANE_DEPARTURE_PERCENT = 10

# Approximate pixel-to-metre scale assumptions for curvature demos.
# Calibrate these values for the actual camera before interpreting metres.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 700

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"

ROI_TOP_RATIO = 0.60
POLY_DEGREE = 2

# Separate smoothing for each lane
LEFT_SMOOTHING_ALPHA = 0.10
RIGHT_SMOOTHING_ALPHA = 0.30

MAX_MISSING_FRAMES = 8

previous_left_fit = None
previous_right_fit = None

left_missing_frames = 0
right_missing_frames = 0


# ==========================================
# RESET TRACKING
# ==========================================

def reset_lane_tracking():

    global previous_left_fit
    global previous_right_fit
    global left_missing_frames
    global right_missing_frames

    previous_left_fit = None
    previous_right_fit = None

    left_missing_frames = 0
    right_missing_frames = 0


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.50), int(height * ROI_TOP_RATIO))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# DETECT LANE POINTS
# ==========================================

def detect_lane_points(roi):

    height, width = roi.shape

    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=120
    )

    left_points = []
    right_points = []

    if lines is None:
        return left_points, right_points

    for line in lines:

        x1, y1, x2, y2 = line.reshape(-1)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.35:
            continue

        # Left lane candidates
        if slope < 0 and x1 < width * 0.65:

            left_points.extend([
                (x1, y1),
                (x2, y2)
            ])

        # Right lane candidates
        elif slope > 0 and x1 > width * 0.35:

            right_points.extend([
                (x1, y1),
                (x2, y2)
            ])

    return left_points, right_points


# ==========================================
# POLYNOMIAL LANE FITTING
# ==========================================


def fit_lane_polynomial(points, height, width):

    if len(points) < 4:
        return None

    points = np.array(points, dtype=np.float64)

    x = points[:, 0]
    y = points[:, 1]

    try:

        coefficients = np.polyfit(
            y,
            x,
            POLY_DEGREE
        )

        y_values = np.linspace(
            int(height * ROI_TOP_RATIO),
            height - 1,
            30
        )

        x_values = np.polyval(
            coefficients,
            y_values
        )

        if not np.all(np.isfinite(x_values)):
            return None

        # Reject estimates far outside the actual frame
        if (
            np.any(x_values < -0.2 * width)
            or np.any(x_values > 1.2 * width)
        ):
            return None

        return coefficients

    except (ValueError, np.linalg.LinAlgError):

        return None


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

def smooth_lane(current_fit, previous_fit, alpha):

    if current_fit is None:
        return previous_fit

    if previous_fit is None:
        return current_fit.copy()

    return (
        alpha * current_fit
        + (1 - alpha) * previous_fit
    )


# ==========================================
# UPDATE LANE TRACKING
# ==========================================

def update_lane_tracking(left_fit, right_fit):

    global previous_left_fit
    global previous_right_fit

    global left_missing_frames
    global right_missing_frames

    # LEFT LANE - stronger smoothing
    if left_fit is not None:

        previous_left_fit = smooth_lane(
            left_fit,
            previous_left_fit,
            LEFT_SMOOTHING_ALPHA
        )

        left_missing_frames = 0

    else:

        left_missing_frames += 1

        if left_missing_frames > MAX_MISSING_FRAMES:
            previous_left_fit = None

    # RIGHT LANE - normal smoothing
    if right_fit is not None:

        previous_right_fit = smooth_lane(
            right_fit,
            previous_right_fit,
            RIGHT_SMOOTHING_ALPHA
        )

        right_missing_frames = 0

    else:

        right_missing_frames += 1

        if right_missing_frames > MAX_MISSING_FRAMES:
            previous_right_fit = None

    return previous_left_fit, previous_right_fit


# ==========================================
# ESTIMATE LANE BOUNDARIES
# ==========================================

def estimate_lane_lines(frame, left_fit, right_fit):

    height, width, _ = frame.shape

    lane_lines = []

    for fit in [left_fit, right_fit]:

        if fit is None:

            lane_lines.append(None)
            continue

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_RATIO)

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(np.clip(x_bottom, 0, width - 1))
        x_top = int(np.clip(x_top, 0, width - 1))

        lane_lines.append((
            x_bottom,
            y_bottom,
            x_top,
            y_top
        ))

    return lane_lines


# ==========================================
# VEHICLE POSITION AND LANE OFFSET
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center, None

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center, None

    left_x = left_line[0]
    right_x = right_line[0]

    lane_width = right_x - left_x

    if lane_width <= 0:
        return None, vehicle_center, None

    lane_center = (left_x + right_x) // 2

    # Positive means vehicle center is right of lane center.
    offset = vehicle_center - lane_center

    # Relative offset as percentage of lane width.
    offset_percentage = (offset / lane_width) * 100

    return offset, lane_center, offset_percentage


def calculate_lane_curvature(left_fit, right_fit, height):

    if left_fit is None or right_fit is None:
        return None, None, None

    try:

        y_eval = height - 1

        # Convert polynomial coefficients to metre scale
        plot_y = np.linspace(0, height - 1, height)

        left_x = np.polyval(left_fit, plot_y)
        right_x = np.polyval(right_fit, plot_y)

        left_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            left_x * XM_PER_PIX,
            2
        )

        right_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            right_x * XM_PER_PIX,
            2
        )

        y_eval_m = y_eval * YM_PER_PIX

        # Calculate left curvature
        left_curverad = (
            (1 + (2 * left_fit_m[0] * y_eval_m
                  + left_fit_m[1]) ** 2) ** 1.5
            / abs(2 * left_fit_m[0])
            if abs(left_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Calculate right curvature
        right_curverad = (
            (1 + (2 * right_fit_m[0] * y_eval_m
                  + right_fit_m[1]) ** 2) ** 1.5
            / abs(2 * right_fit_m[0])
            if abs(right_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Average road curvature
        curvature = (left_curverad + right_curverad) / 2

        # Classify road curvature
        if curvature >= 1000:
            road_type = "STRAIGHT ROAD"

        elif curvature >= 300:
            road_type = "MODERATE CURVE"

        else:
            road_type = "SHARP CURVE"

        return left_curverad, right_curverad, road_type

    except (ValueError, TypeError, np.linalg.LinAlgError):

        return None, None, None



# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset, offset_percentage=None):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    # Use relative offset when both lane boundaries are available.
    if offset_percentage is not None:

        if offset_percentage > LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE RIGHT OF LANE"

        elif offset_percentage < -LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE LEFT OF LANE"

        else:
            return "NORMAL: VEHICLE CENTRED"

    # Fallback for existing unit tests.
    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE CURVES
# ==========================================

def draw_lane_curves(output, left_fit, right_fit):

    height, width, _ = output.shape

    y_values = np.linspace(
        int(height * ROI_TOP_RATIO),
        height - 1,
        50
    )

    for fit in [left_fit, right_fit]:

        if fit is None:
            continue

        x_values = np.polyval(
            fit,
            y_values
        )

        points = []

        for x, y in zip(x_values, y_values):

            x = int(np.clip(x, 0, width - 1))
            y = int(y)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            output,
            [points],
            False,
            (0, 255, 0),
            5
        )


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_lane_lines(
    frame,
    left_fit,
    right_fit,
    offset,
    lane_center,
    warning
):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    draw_lane_curves(
        output,
        left_fit,
        right_fit
    )

    cv2.line(
        output,
        (vehicle_center, height - 1),
        (vehicle_center, int(height * ROI_TOP_RATIO)),
        (255, 0, 0),
        2
    )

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

    if warning.startswith("WARNING"):
        warning_color = (0, 0, 255)

    elif warning.startswith("NORMAL"):
        warning_color = (0, 255, 0)

    else:
        warning_color = (0, 165, 255)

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
# PROCESS FRAME
# ==========================================


def process_frame(frame):

    start_time = time.perf_counter()

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    roi = region_of_interest(edges)

    left_points, right_points = detect_lane_points(roi)

    # Fit lane polynomials using actual frame dimensions
    left_fit = fit_lane_polynomial(
        left_points,
        height,
        width
    )

    right_fit = fit_lane_polynomial(
        right_points,
        height,
        width
    )

    left_fit, right_fit = update_lane_tracking(
        left_fit,
        right_fit
    )

    lane_lines = estimate_lane_lines(
        frame,
        left_fit,
        right_fit
    )

    # Calculate road curvature
    left_curvature, right_curvature, road_type = (
    calculate_lane_curvature(
        left_fit,
        right_fit,
        height
    )
)

    offset, lane_center, offset_percentage = calculate_vehicle_position(
        frame,
        lane_lines
    )

    warning = check_lane_departure(
        offset,
        offset_percentage
    )

    output = draw_lane_lines(
        frame,
        left_fit,
        right_fit,
        offset,
        lane_center,
        warning
    )

    # Display curvature information on the processed frame.
    if road_type is not None:
        cv2.putText(
            output,
            f"Road: {road_type}",
            (30, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if left_curvature is not None and right_curvature is not None:
        # Avoid displaying infinity as a numeric radius.
        if np.isfinite(left_curvature) and np.isfinite(right_curvature):
            average_curvature = (left_curvature + right_curvature) / 2
            curvature_text = f"Curvature: {average_curvature:.1f} m"
        else:
            curvature_text = "Curvature: very large / nearly straight"

        cv2.putText(
            output,
            curvature_text,
            (30, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if offset_percentage is not None:

        cv2.putText(
            output,
            f"Relative Offset: {offset_percentage:.1f}%",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    processing_time = time.perf_counter() - start_time

    fps = (
        1.0 / processing_time
        if processing_time > 0
        else 0
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return output, roi, offset, warning


# ==========================================
# MAIN
# ==========================================

def main():

    reset_lane_tracking()

    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    os.makedirs("output", exist_ok=True)

    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid video properties.")
        video.release()
        return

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
    print("Polynomial Lane Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            output, roi, offset, warning = process_frame(frame)

            out.write(output)

            cv2.imshow(
                "ADAS Lane Detection",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


if __name__ == "__main__":

    main()

import cv2
import numpy as np
import os
import time


# ==========================================
# CONFIGURATION
# ==========================================

WARNING_THRESHOLD = 60

# Relative lane departure threshold
LANE_DEPARTURE_PERCENT = 10

# Approximate pixel-to-metre scale assumptions for curvature demos.
# Calibrate these values for the actual camera before interpreting metres.
YM_PER_PIX = 30 / 720
XM_PER_PIX = 3.7 / 700

INPUT_VIDEO = "videos/road_video.mp4"
OUTPUT_VIDEO = "output/processed_lane_video.mp4"

ROI_TOP_RATIO = 0.60
POLY_DEGREE = 2

# Separate smoothing for each lane
LEFT_SMOOTHING_ALPHA = 0.10
RIGHT_SMOOTHING_ALPHA = 0.30

MAX_MISSING_FRAMES = 8

previous_left_fit = None
previous_right_fit = None

left_missing_frames = 0
right_missing_frames = 0


# ==========================================
# RESET TRACKING
# ==========================================

def reset_lane_tracking():

    global previous_left_fit
    global previous_right_fit
    global left_missing_frames
    global right_missing_frames

    previous_left_fit = None
    previous_right_fit = None

    left_missing_frames = 0
    right_missing_frames = 0


# ==========================================
# REGION OF INTEREST
# ==========================================

def region_of_interest(edges):

    height, width = edges.shape

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.95), height),
        (int(width * 0.50), int(height * ROI_TOP_RATIO))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)


# ==========================================
# DETECT LANE POINTS
# ==========================================

def detect_lane_points(roi):

    height, width = roi.shape

    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=25,
        minLineLength=25,
        maxLineGap=120
    )

    left_points = []
    right_points = []

    if lines is None:
        return left_points, right_points

    for line in lines:

        x1, y1, x2, y2 = line.reshape(-1)

        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if abs(slope) < 0.35:
            continue

        # Left lane candidates
        if slope < 0 and x1 < width * 0.65:

            left_points.extend([
                (x1, y1),
                (x2, y2)
            ])

        # Right lane candidates
        elif slope > 0 and x1 > width * 0.35:

            right_points.extend([
                (x1, y1),
                (x2, y2)
            ])

    return left_points, right_points


# ==========================================
# POLYNOMIAL LANE FITTING
# ==========================================


def fit_lane_polynomial(points, height, width):

    if len(points) < 4:
        return None

    points = np.array(points, dtype=np.float64)

    x = points[:, 0]
    y = points[:, 1]

    try:

        coefficients = np.polyfit(
            y,
            x,
            POLY_DEGREE
        )

        y_values = np.linspace(
            int(height * ROI_TOP_RATIO),
            height - 1,
            30
        )

        x_values = np.polyval(
            coefficients,
            y_values
        )

        if not np.all(np.isfinite(x_values)):
            return None

        # Reject estimates far outside the actual frame
        if (
            np.any(x_values < -0.2 * width)
            or np.any(x_values > 1.2 * width)
        ):
            return None

        return coefficients

    except (ValueError, np.linalg.LinAlgError):

        return None


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

def smooth_lane(current_fit, previous_fit, alpha):

    if current_fit is None:
        return previous_fit

    if previous_fit is None:
        return current_fit.copy()

    return (
        alpha * current_fit
        + (1 - alpha) * previous_fit
    )


# ==========================================
# UPDATE LANE TRACKING
# ==========================================

def update_lane_tracking(left_fit, right_fit):

    global previous_left_fit
    global previous_right_fit

    global left_missing_frames
    global right_missing_frames

    # LEFT LANE - stronger smoothing
    if left_fit is not None:

        previous_left_fit = smooth_lane(
            left_fit,
            previous_left_fit,
            LEFT_SMOOTHING_ALPHA
        )

        left_missing_frames = 0

    else:

        left_missing_frames += 1

        if left_missing_frames > MAX_MISSING_FRAMES:
            previous_left_fit = None

    # RIGHT LANE - normal smoothing
    if right_fit is not None:

        previous_right_fit = smooth_lane(
            right_fit,
            previous_right_fit,
            RIGHT_SMOOTHING_ALPHA
        )

        right_missing_frames = 0

    else:

        right_missing_frames += 1

        if right_missing_frames > MAX_MISSING_FRAMES:
            previous_right_fit = None

    return previous_left_fit, previous_right_fit


# ==========================================
# ESTIMATE LANE BOUNDARIES
# ==========================================

def estimate_lane_lines(frame, left_fit, right_fit):

    height, width, _ = frame.shape

    lane_lines = []

    for fit in [left_fit, right_fit]:

        if fit is None:

            lane_lines.append(None)
            continue

        y_bottom = height - 1
        y_top = int(height * ROI_TOP_RATIO)

        x_bottom = int(
            np.polyval(fit, y_bottom)
        )

        x_top = int(
            np.polyval(fit, y_top)
        )

        x_bottom = int(np.clip(x_bottom, 0, width - 1))
        x_top = int(np.clip(x_top, 0, width - 1))

        lane_lines.append((
            x_bottom,
            y_bottom,
            x_top,
            y_top
        ))

    return lane_lines


# ==========================================
# VEHICLE POSITION AND LANE OFFSET
# ==========================================

def calculate_vehicle_position(frame, lane_lines):

    height, width, _ = frame.shape

    vehicle_center = width // 2

    if lane_lines is None:
        return None, vehicle_center, None

    left_line, right_line = lane_lines

    if left_line is None or right_line is None:
        return None, vehicle_center, None

    left_x = left_line[0]
    right_x = right_line[0]

    lane_width = right_x - left_x

    if lane_width <= 0:
        return None, vehicle_center, None

    lane_center = (left_x + right_x) // 2

    # Positive means vehicle center is right of lane center.
    offset = vehicle_center - lane_center

    # Relative offset as percentage of lane width.
    offset_percentage = (offset / lane_width) * 100

    return offset, lane_center, offset_percentage


def calculate_lane_curvature(left_fit, right_fit, height):

    if left_fit is None or right_fit is None:
        return None, None, None

    try:

        y_eval = height - 1

        # Convert polynomial coefficients to metre scale
        plot_y = np.linspace(0, height - 1, height)

        left_x = np.polyval(left_fit, plot_y)
        right_x = np.polyval(right_fit, plot_y)

        left_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            left_x * XM_PER_PIX,
            2
        )

        right_fit_m = np.polyfit(
            plot_y * YM_PER_PIX,
            right_x * XM_PER_PIX,
            2
        )

        y_eval_m = y_eval * YM_PER_PIX

        # Calculate left curvature
        left_curverad = (
            (1 + (2 * left_fit_m[0] * y_eval_m
                  + left_fit_m[1]) ** 2) ** 1.5
            / abs(2 * left_fit_m[0])
            if abs(left_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Calculate right curvature
        right_curverad = (
            (1 + (2 * right_fit_m[0] * y_eval_m
                  + right_fit_m[1]) ** 2) ** 1.5
            / abs(2 * right_fit_m[0])
            if abs(right_fit_m[0]) > 1e-9
            else float("inf")
        )

        # Average road curvature
        curvature = (left_curverad + right_curverad) / 2

        # Classify road curvature
        if curvature >= 1000:
            road_type = "STRAIGHT ROAD"

        elif curvature >= 300:
            road_type = "MODERATE CURVE"

        else:
            road_type = "SHARP CURVE"

        return left_curverad, right_curverad, road_type

    except (ValueError, TypeError, np.linalg.LinAlgError):

        return None, None, None



# ==========================================
# LANE DEPARTURE WARNING
# ==========================================

def check_lane_departure(offset, offset_percentage=None):

    if offset is None:

        return "LANE DETECTION UNAVAILABLE"

    # Use relative offset when both lane boundaries are available.
    if offset_percentage is not None:

        if offset_percentage > LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE RIGHT OF LANE"

        elif offset_percentage < -LANE_DEPARTURE_PERCENT:
            return "WARNING: VEHICLE LEFT OF LANE"

        else:
            return "NORMAL: VEHICLE CENTRED"

    # Fallback for existing unit tests.
    if offset > WARNING_THRESHOLD:

        return "WARNING: VEHICLE RIGHT OF LANE"

    elif offset < -WARNING_THRESHOLD:

        return "WARNING: VEHICLE LEFT OF LANE"

    else:

        return "NORMAL: VEHICLE CENTRED"


# ==========================================
# DRAW LANE CURVES
# ==========================================

def draw_lane_curves(output, left_fit, right_fit):

    height, width, _ = output.shape

    y_values = np.linspace(
        int(height * ROI_TOP_RATIO),
        height - 1,
        50
    )

    for fit in [left_fit, right_fit]:

        if fit is None:
            continue

        x_values = np.polyval(
            fit,
            y_values
        )

        points = []

        for x, y in zip(x_values, y_values):

            x = int(np.clip(x, 0, width - 1))
            y = int(y)

            points.append([x, y])

        points = np.array(
            points,
            dtype=np.int32
        )

        cv2.polylines(
            output,
            [points],
            False,
            (0, 255, 0),
            5
        )


# ==========================================
# DRAW INFORMATION
# ==========================================

def draw_lane_lines(
    frame,
    left_fit,
    right_fit,
    offset,
    lane_center,
    warning
):

    output = frame.copy()

    height, width, _ = frame.shape

    vehicle_center = width // 2

    draw_lane_curves(
        output,
        left_fit,
        right_fit
    )

    cv2.line(
        output,
        (vehicle_center, height - 1),
        (vehicle_center, int(height * ROI_TOP_RATIO)),
        (255, 0, 0),
        2
    )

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

    if warning.startswith("WARNING"):
        warning_color = (0, 0, 255)

    elif warning.startswith("NORMAL"):
        warning_color = (0, 255, 0)

    else:
        warning_color = (0, 165, 255)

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
# PROCESS FRAME
# ==========================================


def process_frame(frame):

    start_time = time.perf_counter()

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    roi = region_of_interest(edges)

    left_points, right_points = detect_lane_points(roi)

    # Fit lane polynomials using actual frame dimensions
    left_fit = fit_lane_polynomial(
        left_points,
        height,
        width
    )

    right_fit = fit_lane_polynomial(
        right_points,
        height,
        width
    )

    left_fit, right_fit = update_lane_tracking(
        left_fit,
        right_fit
    )

    lane_lines = estimate_lane_lines(
        frame,
        left_fit,
        right_fit
    )

    # Calculate road curvature
    left_curvature, right_curvature, road_type = (
    calculate_lane_curvature(
        left_fit,
        right_fit,
        height
    )
)

    offset, lane_center, offset_percentage = calculate_vehicle_position(
        frame,
        lane_lines
    )

    warning = check_lane_departure(
        offset,
        offset_percentage
    )

    output = draw_lane_lines(
        frame,
        left_fit,
        right_fit,
        offset,
        lane_center,
        warning
    )

    # Display curvature information on the processed frame.
    if road_type is not None:
        cv2.putText(
            output,
            f"Road: {road_type}",
            (30, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if left_curvature is not None and right_curvature is not None:
        # Avoid displaying infinity as a numeric radius.
        if np.isfinite(left_curvature) and np.isfinite(right_curvature):
            average_curvature = (left_curvature + right_curvature) / 2
            curvature_text = f"Curvature: {average_curvature:.1f} m"
        else:
            curvature_text = "Curvature: very large / nearly straight"

        cv2.putText(
            output,
            curvature_text,
            (30, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    if offset_percentage is not None:

        cv2.putText(
            output,
            f"Relative Offset: {offset_percentage:.1f}%",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    processing_time = time.perf_counter() - start_time

    fps = (
        1.0 / processing_time
        if processing_time > 0
        else 0
    )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (30, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    return output, roi, offset, warning


# ==========================================
# MAIN
# ==========================================

def main():

    reset_lane_tracking()

    video = cv2.VideoCapture(INPUT_VIDEO)

    if not video.isOpened():

        print("Error: Cannot open input video.")
        return

    os.makedirs("output", exist_ok=True)

    fps = video.get(cv2.CAP_PROP_FPS)

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0 or width <= 0 or height <= 0:

        print("Error: Invalid video properties.")
        video.release()
        return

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
    print("Polynomial Lane Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = video.read()

            if not success:

                print("Video processing completed.")
                break

            output, roi, offset, warning = process_frame(frame)

            out.write(output)

            cv2.imshow(
                "ADAS Lane Detection",
                output
            )

            cv2.imshow(
                "Region of Interest",
                roi
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        video.release()
        out.release()
        cv2.destroyAllWindows()

    print("----------------------------------")
    print("Processed video saved:")
    print(OUTPUT_VIDEO)
    print("----------------------------------")


if __name__ == "__main__":

    main()
