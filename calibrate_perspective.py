"""
Perspective Calibration Tool
Adjusts parking space positions from static image to match video frames
by finding perspective transformation between the two.
"""

import cv2
import numpy as np
import pickle
import os

def find_perspective_transform(image_path, video_path):
    """
    Find perspective transformation between static image and video frame.
    Returns the homography matrix to transform points.
    """
    
    # Load reference image
    ref_img = cv2.imread(image_path)
    if ref_img is None:
        print(f"Error: Could not load reference image: {image_path}")
        return None
    
    # Load first frame from video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return None
    
    ret, video_frame = cap.read()
    cap.release()
    
    if not ret or video_frame is None:
        print("Error: Could not read first video frame")
        return None
    
    # Detect features in both images
    print("Detecting features in reference image...")
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    
    print("Detecting features in video frame...")
    video_gray = cv2.cvtColor(video_frame, cv2.COLOR_BGR2GRAY)
    
    # Use ORB or SIFT for feature detection
    orb = cv2.ORB_create(nfeatures=500)
    
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(video_gray, None)
    
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        print("Not enough features detected. Using manual calibration...")
        return None
    
    # Match features
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    
    if len(matches) < 4:
        print("Not enough matches found. Using manual calibration...")
        return None
    
    # Extract matching points
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches[:100]])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches[:100]])
    
    # Find homography
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    
    return H

def transform_spaces(posList, H):
    """
    Transform parking space positions using homography matrix.
    """
    if H is None:
        print("Warning: No valid homography. Returning original positions.")
        return posList
    
    transformed = []
    for x, y in posList:
        # Add homogeneous coordinate
        point = np.array([[[x, y]]], dtype=np.float32)
        # Apply transformation
        transformed_point = cv2.perspectiveTransform(point, H)
        new_x, new_y = transformed_point[0][0]
        transformed.append((int(new_x), int(new_y)))
    
    return transformed

def manual_calibration(image_path, video_path, posList):
    """
    Manual calibration: User selects 4 corner points in both images to establish mapping.
    """
    ref_img = cv2.imread(image_path)
    
    if ref_img is None:
        print(f"Error: Could not load reference image: {image_path}")
        return None
    
    cap = cv2.VideoCapture(video_path)
    ret, video_frame = cap.read()
    cap.release()
    
    if not ret or video_frame is None:
        print("Error: Could not read video frame")
        return None
    
    ref_points = []
    video_points = []
    
    print("\n" + "="*50)
    print("MANUAL CALIBRATION")
    print("="*50)
    print("Step 1: Click 4 corner points in REFERENCE IMAGE")
    print("(Top-left, Top-right, Bottom-left, Bottom-right)")
    print("Press any key after each click. Close window when done.")
    print("="*50 + "\n")
    
    def click_ref(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(ref_points) < 4:
            ref_points.append([x, y])
            print(f"Reference point {len(ref_points)}: ({x}, {y})")
    
    cv2.imshow("Reference Image - Click 4 corners", ref_img)
    cv2.setMouseCallback("Reference Image - Click 4 corners", click_ref)
    
    while len(ref_points) < 4:
        if cv2.waitKey(0) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            return None
    
    cv2.destroyAllWindows()
    
    print("\nStep 2: Click 4 corner points in VIDEO FRAME")
    print("(Top-left, Top-right, Bottom-left, Bottom-right)")
    print("="*50 + "\n")
    
    def click_video(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(video_points) < 4:
            video_points.append([x, y])
            print(f"Video point {len(video_points)}: ({x}, {y})")
    
    cv2.imshow("Video Frame - Click 4 corners", video_frame)
    cv2.setMouseCallback("Video Frame - Click 4 corners", click_video)
    
    while len(video_points) < 4:
        if cv2.waitKey(0) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            return None
    
    cv2.destroyAllWindows()
    
    # Calculate homography from the 4 point pairs
    pts1 = np.float32(ref_points)
    pts2 = np.float32(video_points)
    H = cv2.getPerspectiveTransform(pts1, pts2)
    
    print("\nHomography matrix calculated successfully!")
    return H

def main():
    image_path = 'sample_vid/test.png'
    video_path = 'sample_vid/carPark.mp4'
    
    if not os.path.exists('CarParkPos'):
        print("Error: No parking positions found. Run space_picker.py first.")
        return
    
    if not os.path.exists(image_path):
        print(f"Error: Reference image not found at {image_path}")
        print(f"Available files in sample_vid/: {os.listdir('sample_vid/')}")
        return
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    
    with open('CarParkPos', 'rb') as f:
        posList = pickle.load(f)
    
    print(f"Loaded {len(posList)} parking spaces")
    
    # Try automatic perspective detection
    print("\nAttempting automatic perspective detection...")
    H = find_perspective_transform(image_path, video_path)
    
    if H is not None:
        print("✓ Automatic calibration successful!")
        transformed_posList = transform_spaces(posList, H)
    else:
        # Fall back to manual calibration
        print("\n✗ Automatic calibration failed. Starting manual calibration...")
        H = manual_calibration(image_path, video_path, posList)
        
        if H is None:
            print("Calibration cancelled. Using original positions.")
            transformed_posList = posList
        else:
            print("✓ Manual calibration successful!")
            transformed_posList = transform_spaces(posList, H)
    
    # Save transformed positions
    with open('CarParkPos_Calibrated', 'wb') as f:
        pickle.dump(transformed_posList, f)
    
    print(f"\n✓ Calibrated positions saved to: CarParkPos_Calibrated")
    print(f"✓ Original positions saved to: CarParkPos")
    print(f"\nTo use calibrated positions in main.py, the code will automatically")
    print(f"load them if available, or use original positions as fallback.")

if __name__ == "__main__":
    main()
