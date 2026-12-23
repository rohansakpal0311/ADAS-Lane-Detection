
# ADAS Lane Detection and Lane Departure Warning System

## 1. Project Overview

This project implements a simplified Advanced Driver Assistance System (ADAS) using Python and OpenCV.

The system detects road lane markings from video footage, estimates the vehicle's position relative to the detected lane centre, and displays a basic Lane Departure Warning (LDW).

A Streamlit dashboard provides a graphical interface for uploading road videos, visualizing the processing results, and downloading processed videos.

This is an educational software prototype and is not intended for real vehicle control or safety-critical applications.

## 2. Project Objectives

- Detect lane markings using computer vision.
- Process road videos frame by frame.
- Estimate vehicle position relative to the lane.
- Implement basic lane departure warning logic.
- Visualize results through a Streamlit dashboard.
- Apply automated testing to warning logic.

## 3. Features

- Grayscale image conversion.
- Gaussian noise reduction.
- Canny edge detection.
- Region of Interest (ROI) extraction.
- Hough Line Transformation.
- Lane line averaging.
- Vehicle position estimation.
- Lane Departure Warning (LDW).
- Processed video generation.
- Streamlit dashboard.
- Video upload and processed video download.
- Automated unit tests.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| OpenCV | Computer vision |
| NumPy | Numerical operations |
| Streamlit | Web dashboard |
| Matplotlib | Visualization |
| Unittest | Automated testing |

## 5. System Architecture

Input Road Video
       |
       v
Frame Extraction
       |
       v
Grayscale Conversion
       |
       v
Gaussian Blur
       |
       v
Canny Edge Detection
       |
       v
Region of Interest
       |
       v
Hough Line Transformation
       |
       v
Lane Line Averaging
       |
       v
Vehicle Position Estimation
       |
       v
Lane Departure Warning
       |
       v
Processed Video Output

## 6. Project Structure

ADAS-Lane-Detection/
│
├── videos/
│   └── road_video.mp4
│
├── output/
│   └── processed_lane_video.mp4
│
├── src/
│   ├── video_reader.py
│   └── lane_detection.py
│
├── tests/
│   └── test_lane_departure.py
│
├── app.py
├── requirements.txt
└── README.md

## 7. Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Navigate to the project:

cd ADAS-Lane-Detection

Create a virtual environment:

python -m venv venv

Activate the environment on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## 8. Run the Application

Run the OpenCV lane detection system:

python src/lane_detection.py

Launch the Streamlit dashboard:

streamlit run app.py

Upload a road video to view the lane detection and warning results.

## 9. Run Automated Tests

Execute:

python -m unittest discover -s tests -v

The current test suite checks:

- Normal vehicle position.
- Vehicle shifted right.
- Vehicle shifted left.
- Lane detection unavailable.

## 10. Future Improvements

- Improved lane detection under different lighting conditions.
- Curved lane detection.
- Lane tracking across consecutive frames.
- Perspective transformation and bird's-eye view.
- Distance estimation and vehicle trajectory analysis.
- Improved lane departure detection using temporal information.
- Integration with automotive communication concepts.
- More comprehensive automated testing.

## 11. Disclaimer

This project is developed for educational and portfolio purposes.

It is not a production-ready ADAS solution and has not been validated for real-world vehicle operation or safety-critical use.
