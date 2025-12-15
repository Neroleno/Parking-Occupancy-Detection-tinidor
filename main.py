import cv2
import numpy as np
import pickle
import os

def detect_parking_spaces_automatic(img):
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Detect white lines (high brightness, low saturation)
    # White in HSV: high V (brightness), low S (saturation)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    white_mask = cv2.inRange(img_hsv, lower_white, upper_white)
    

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(white_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by size 
    line_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:  # Minimum area threshold
            x, y, w, h = cv2.boundingRect(contour)
            if w > 20 or h > 20:  
                line_contours.append((x, y, w, h))
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Use edge detection to find parking space boundaries
    edges = cv2.Canny(gray, 50, 150)
    
    # Dilate edges to connect nearby lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    # Find contours in edges
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    parking_spaces = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 3000 < area < 8000: 
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / (h + 0.001)
            if 1.8 < aspect_ratio < 3.0:
                parking_spaces.append((x, y, w, h))
    
    return parking_spaces

def calculate_occupancy(roi, edge_threshold):
    if roi.size == 0:
        return 0.0
    
    # 1. DARK PIXEL DETECTION 
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_channel = hsv_roi[:, :, 2]
    dark_pixels = v_channel < 121  # Darker threshold
    darkness_ratio = np.count_nonzero(dark_pixels) / roi.size
    
    # 2. SATURATION DETECTION 
    s_channel = hsv_roi[:, :, 1]
    low_saturation = s_channel < 60
    low_sat_ratio = np.count_nonzero(low_saturation) / roi.size
    
    # 3. EDGE DENSITY (adaptive thresholded Sobel magnitude / EPR)
    Ix = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
    Iy = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(Ix, Iy)

    # Adaptive threshold around the nominal edge_threshold value
    mean_mag = magnitude.mean()
    std_mag = magnitude.std()
    adaptive_threshold = mean_mag + 0.5 * std_mag

    # Clamp adaptive threshold to a band around the provided edge_threshold
    min_thresh = edge_threshold * 0.5
    max_thresh = edge_threshold * 1.5
    adaptive_threshold = np.clip(adaptive_threshold, min_thresh, max_thresh)

    edges = magnitude > adaptive_threshold
    edge_ratio = np.count_nonzero(edges) / roi.size
    
    # 4. INTENSITY VARIANCE 
    variance = gray_roi.astype(np.float32).std()
    variance_score = min(variance / 40, 1.0) 
    
    # 5. LOCAL CONTRAST 
    # Calculate local standard deviation
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    local_mean = cv2.morphologyEx(gray_roi, cv2.MORPH_OPEN, kernel)
    local_contrast = np.abs(gray_roi.astype(np.float32) - local_mean.astype(np.float32)).mean()
    contrast_score = min(local_contrast / 30, 1.0)
    
    # 6. HISTOGRAM ANALYSIS (Cars have more peak intensity)
    hist = cv2.calcHist([gray_roi], [0], None, [256], [0, 256])
    hist_std = hist.std()
    hist_score = min(hist_std / 50, 1.0)
    
    # Weighted combination
    occupancy_score = (
        0.15 * darkness_ratio +      # Dark pixels = occupied
        0.20 * edge_ratio +          # More edges = car texture
        0.20 * variance_score +      # More variance = car
        0.15 * contrast_score +      # More contrast = car
        0.18 * low_sat_ratio +       # Low saturation = car
        0.05 * hist_score            # Histogram variation
    )

    # Shadow guard: dark but low-texture regions are likely shadows, not cars
    if darkness_ratio > 0.35 and edge_ratio < 0.02 and variance_score < 0.35:
        occupancy_score *= 0.4
    
    return min(occupancy_score, 1.0)

def check_parking_space(img, posList):
    width, height = 107, 48 
    occupancy_threshold = 0.33  
    space_counter = 0
    occupied_counter = 0

    for pos in posList:
        x, y = pos

        # Extract the ROI from the image
        imgCrop = img[y:y+height, x:x+width]
        
        # Skip if ROI is empty or out of bounds
        if imgCrop.size == 0:
            continue
        
        # Calculate occupancy score
        occupancy_score = calculate_occupancy(imgCrop, edge_threshold=40.0)
        
        # Determine Status
        if occupancy_score < occupancy_threshold:
            # FREE SPACE -> Green
            color = (0, 255, 0) 
            space_counter += 1
        else:
            # OCCUPIED -> Red
            color = (0, 0, 255)
            occupied_counter += 1

        # Bounding Box
        cv2.rectangle(img, pos, (pos[0] + width, pos[1] + height), color, 2)
        
        # Draw occupancy score 
        text = f"{occupancy_score:.2f}"
        text_color = (255, 255, 255)  # White text
        cv2.putText(img, text, (x + 5, y + height - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, text_color, 1)

    # Display Total Statistics
    total_spaces = len(posList)
    cv2.rectangle(img, (0, 0), (280, 60), (0, 0, 0), -1)  # Black background
    cv2.putText(img, f'Free: {space_counter}/{total_spaces}', (10, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(img, f'Occupied: {occupied_counter}', (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

def main():
    # Load the video
    video_path = 'sample_vid/carPark.mp4'
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    # load calibrated positions first (perspective-corrected)
    posList = None
    if os.path.exists('CarParkPos_Calibrated'):
        try:
            with open('CarParkPos_Calibrated', 'rb') as f:
                posList = pickle.load(f)
            print(f"✓ Loaded {len(posList)} calibrated parking spaces from CarParkPos_Calibrated")
        except:
            print("Warning: Could not load calibrated positions, falling back to original")
            posList = None
    
    if posList is None:
        if os.path.exists('CarParkPos'):
            try:
                with open('CarParkPos', 'rb') as f:
                    posList = pickle.load(f)
                print(f"✓ Loaded {len(posList)} pre-defined parking spaces from CarParkPos")
            except:
                posList = None

    if not posList:
        print("No pre-defined spaces found. Auto-detecting from first frame...")
        success, frame = cap.read()
        if success and frame is not None:
            parking_spaces = detect_parking_spaces_automatic(frame)
            posList = [(x, y) for x, y, w, h in parking_spaces]
            print(f"Auto-detected {len(posList)} parking spaces")
            with open('CarParkPos', 'wb') as f:
                pickle.dump(posList, f)
        else:
            print("Error: Could not read video frame")
            return
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
    
    print("\n" + "="*50)
    print("Press 'q' to quit | 's' to save screenshot")
    print("="*50 + "\n")

    while True:
        #loop
        if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(cv2.CAP_PROP_FRAME_COUNT):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
        success, img = cap.read()
        if not success or img is None:
            break
        check_parking_space(img, posList)
        
        cv2.imshow("Parking Lot Occupancy Detection", img)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            cv2.imwrite('parking_detection_screenshot.png', img)
            print("Screenshot saved as 'parking_detection_screenshot.png'")
            
    cap.release()
    cv2.destroyAllWindows()
    print("Detection completed.")

if __name__ == "__main__":
    main()