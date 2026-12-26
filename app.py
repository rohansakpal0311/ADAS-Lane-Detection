
import streamlit as st
import cv2
import os
import tempfile
import time
import pandas as pd

from src.lane_detection import process_frame


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="ADAS Lane Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 ADAS Lane Detection System")

st.markdown("### Advanced Driver Assistance System")

st.write(
    "Lane detection and lane departure warning "
    "using Computer Vision and OpenCV."
)

st.divider()


# =====================================
# VIDEO UPLOAD
# =====================================

st.subheader("Upload Road Video")

uploaded_file = st.file_uploader(
    "Choose a road video",
    type=["mp4", "avi", "mov"]
)


# =====================================
# VIDEO PROCESSING
# =====================================

if uploaded_file is not None:

    st.success("Video uploaded successfully!")

    input_path = None
    output_path = None

    try:

        # Save uploaded video temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            input_path = temp_file.name

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            st.error("Unable to open uploaded video.")
            st.stop()

        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if video_fps <= 0:
            video_fps = 25.0

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if width <= 0 or height <= 0:
            st.error("Invalid video dimensions.")
            st.stop()

        # =====================================
        # CREATE OUTPUT VIDEO
        # =====================================

        output_temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        output_path = output_temp.name
        output_temp.close()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            video_fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            st.error("Unable to create processed video.")
            st.stop()

        # =====================================
        # DASHBOARD LAYOUT
        # =====================================

        st.subheader("ADAS Processing")

        original_col, processed_col = st.columns(2)

        with original_col:
            st.write("Original Video")
            original_display = st.empty()

        with processed_col:
            st.write("Processed Video")
            processed_display = st.empty()

        progress = st.progress(0)

        status_text = st.empty()
        warning_display = st.empty()
        offset_display = st.empty()

        # =====================================
        # PERFORMANCE DASHBOARD
        # =====================================

        st.divider()

        st.subheader("ADAS Performance Evaluation")

        metric_col1, metric_col2, metric_col3, metric_col4 = (
            st.columns(4)
        )

        detection_rate_display = metric_col1.empty()
        missing_frames_display = metric_col2.empty()
        processing_time_display = metric_col3.empty()
        processing_fps_display = metric_col4.empty()

        # =====================================
        # PERFORMANCE COUNTERS
        # =====================================

        frame_count = 0

        valid_lane_frames = 0
        missing_lane_frames = 0

        total_processing_time = 0.0

        performance_records = []

        video_processing_start = time.perf_counter()

        # =====================================
        # PROCESS VIDEO
        # =====================================

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_start_time = time.perf_counter()

                output, roi, offset, warning = process_frame(frame)

                frame_processing_time = (
                    time.perf_counter() - frame_start_time
                )

                total_processing_time += frame_processing_time

                # Save processed frame
                writer.write(output)

                frame_count += 1

                # =====================================
                # LANE DETECTION COUNTERS
                # =====================================

                if offset is not None:
                    valid_lane_frames += 1
                    detection_status = "Available"
                else:
                    missing_lane_frames += 1
                    detection_status = "Unavailable"

                # =====================================
                # CALCULATE PERFORMANCE
                # =====================================

                detection_rate = (
                    valid_lane_frames / frame_count
                ) * 100

                average_processing_time = (
                    total_processing_time / frame_count
                ) * 1000

                processing_fps = (
                    frame_count / total_processing_time
                    if total_processing_time > 0
                    else 0
                )

                individual_fps = (
                    1 / frame_processing_time
                    if frame_processing_time > 0
                    else 0
                )

                # =====================================
                # SAVE FRAME-BY-FRAME RESULTS
                # =====================================

                performance_records.append({
                    "Frame": frame_count,
                    "Lane_Offset_Pixels": (
                        offset if offset is not None else "Unavailable"
                    ),
                    "Detection_Status": detection_status,
                    "Warning": warning,
                    "Processing_Time_ms": round(
                        frame_processing_time * 1000, 2
                    ),
                    "Processing_FPS": round(
                        individual_fps, 2
                    )
                })

                # =====================================
                # CONVERT BGR TO RGB
                # =====================================

                original_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                processed_rgb = cv2.cvtColor(
                    output,
                    cv2.COLOR_BGR2RGB
                )

                # =====================================
                # DISPLAY VIDEOS
                # =====================================

                original_display.image(
                    original_rgb,
                    channels="RGB",
                    use_container_width=True
                )

                processed_display.image(
                    processed_rgb,
                    channels="RGB",
                    use_container_width=True
                )

                # =====================================
                # WARNING DISPLAY
                # =====================================

                if warning.startswith("WARNING"):
                    warning_display.error(warning)

                elif warning.startswith("NORMAL"):
                    warning_display.success(warning)

                else:
                    warning_display.warning(warning)

                # =====================================
                # OFFSET DISPLAY
                # =====================================

                if offset is not None:

                    offset_display.metric(
                        "Lane Offset",
                        f"{offset} pixels"
                    )

                else:

                    offset_display.metric(
                        "Lane Offset",
                        "Unavailable"
                    )

                # =====================================
                # UPDATE PERFORMANCE METRICS
                # =====================================

                detection_rate_display.metric(
                    "Valid Lane Estimate Rate",
                    f"{detection_rate:.2f}%"
                )

                missing_frames_display.metric(
                    "Missing Lane Estimates",
                    missing_lane_frames
                )

                processing_time_display.metric(
                    "Average Processing Time",
                    f"{average_processing_time:.2f} ms"
                )

                processing_fps_display.metric(
                    "Processing FPS",
                    f"{processing_fps:.2f}"
                )

                # =====================================
                # UPDATE PROGRESS
                # =====================================

                if total_frames > 0:

                    progress.progress(
                        min(frame_count / total_frames, 1.0)
                    )

                status_text.write(
                    f"Processing frame {frame_count} "
                    f"of {total_frames}"
                )

        finally:

            cap.release()
            writer.release()

        # =====================================
        # PROCESSING COMPLETED
        # =====================================

        video_processing_time = (
            time.perf_counter() - video_processing_start
        )

        if frame_count == 0:

            st.error("No frames were processed.")

        else:

            progress.progress(1.0)

            status_text.success(
                "Video processing completed!"
            )

            st.success(
                "Processed video is ready for download."
            )

            # =====================================
            # FINAL PERFORMANCE REPORT
            # =====================================

            st.divider()

            st.subheader("Final Performance Report")

            final_detection_rate = (
                valid_lane_frames / frame_count
            ) * 100

            final_average_time = (
                total_processing_time / frame_count
            ) * 1000

            final_processing_fps = (
                frame_count / total_processing_time
                if total_processing_time > 0
                else 0
            )

            final_col1, final_col2, final_col3 = st.columns(3)

            final_col1.metric(
                "Total Frames Processed",
                frame_count
            )

            final_col2.metric(
                "Valid Lane Estimate Rate",
                f"{final_detection_rate:.2f}%"
            )

            final_col3.metric(
                "Missing Lane Estimates",
                missing_lane_frames
            )

            final_col4, final_col5, final_col6 = st.columns(3)

            final_col4.metric(
                "Average Processing Time",
                f"{final_average_time:.2f} ms"
            )

            final_col5.metric(
                "Processing FPS",
                f"{final_processing_fps:.2f}"
            )

            final_col6.metric(
                "Total Video Processing Time",
                f"{video_processing_time:.2f} seconds"
            )

            # =====================================
            # CSV PERFORMANCE REPORT
            # =====================================

            st.divider()

            st.subheader("Download Performance Report")

            performance_df = pd.DataFrame(
                performance_records
            )

            csv_data = performance_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download CSV Performance Report",
                data=csv_data,
                file_name="adas_performance_report.csv",
                mime="text/csv"
            )

            # Show frame-by-frame results
            with st.expander("View Frame-by-Frame Results"):

                st.dataframe(
                    performance_df,
                    use_container_width=True
                )

            # =====================================
            # DOWNLOAD PROCESSED VIDEO
            # =====================================

            with open(output_path, "rb") as processed_file:

                st.download_button(
                    label="⬇️ Download Processed Video",
                    data=processed_file.read(),
                    file_name="processed_lane_video.mp4",
                    mime="video/mp4"
                )

    finally:

        # Remove temporary input file
        if input_path and os.path.exists(input_path):
            os.remove(input_path)

        # Keep output_path available for download.
        # It remains a temporary file.


else:

    st.info(
        "Upload a road video to start ADAS lane detection."
    )


# =====================================
# PROJECT INFORMATION
# =====================================

st.divider()

st.subheader("Project Information")

col1, col2, col3 = st.columns(3)

col1.metric("Technology", "OpenCV")
col2.metric("Language", "Python")
col3.metric("System", "ADAS / LDW")

st.caption(
    "Educational prototype — not intended for real vehicle "
    "control or safety-critical use."
)
