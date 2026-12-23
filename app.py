
import streamlit as st
import cv2
import os
import tempfile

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

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 25.0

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

        # Create temporary output video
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
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            st.error("Unable to create processed video.")
            st.stop()

        # Dashboard layout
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

        frame_count = 0

        # Process video
        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                output, roi, offset, warning = process_frame(frame)

                # Save processed frame
                writer.write(output)

                # Convert BGR to RGB
                original_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                processed_rgb = cv2.cvtColor(
                    output,
                    cv2.COLOR_BGR2RGB
                )

                # Display videos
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

                # Warning display
                if warning.startswith("WARNING"):
                    warning_display.error(warning)

                elif warning.startswith("NORMAL"):
                    warning_display.success(warning)

                else:
                    warning_display.warning(warning)

                # Offset display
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

                frame_count += 1

                if total_frames > 0:
                    progress.progress(
                        min(frame_count / total_frames, 1.0)
                    )

                status_text.write(
                    f"Processing frame {frame_count} of {total_frames}"
                )

        finally:
            cap.release()
            writer.release()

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

            # Download processed video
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

        # Keep output_path available for the download button.
        # It is a temporary file and can be removed later.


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
