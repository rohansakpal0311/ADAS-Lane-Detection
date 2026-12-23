
import cv2


def read_video(video_path):

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        print("Error: Cannot open video.")
        return

    print("Video started successfully!")
    print("Press Q to close the video.")

    while True:

        success, frame = video.read()

        if not success:
            print("Video finished.")
            break

        cv2.imshow("ADAS - Original Road Video", frame)

        # Wait 1 millisecond between frames
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    read_video("videos/road_video.mp4")
