import cv2
import numpy as np
import pickle
import os

def detect_parking_spaces(img, debug=False):
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 40, 255])
    white_mask = cv2.inRange(img_hsv, lower_white, upper_white)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    

    # Convert to grayscale and apply threshold to find dark areas (potential parking spaces)
    _, dark_regions = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    
    # EDGE DETECTION 
    edges = cv2.Canny(gray, 30, 100)
    
    # Dilate edges to connect nearby lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=2)
    
    # Combine white lines, edges, and dark regions
    combined = cv2.bitwise_or(white_mask, edges)
    combined = cv2.bitwise_or(combined, dark_regions)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    #FIND CONTOURS
    contours, _ = cv2.findContours(combined, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    parking_spaces = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 1500 < area < 15000:  # Larger range
            x, y, w, h = cv2.boundingRect(contour)
            
            # Minimum dimensions
            if w > 40 and h > 25:
                aspect_ratio = w / (h + 0.001)
                if 1.2 < aspect_ratio < 4.5:
                    if (w * h) > 1500:
                        parking_spaces.append((x, y, w, h))
    
    # Remove duplicate/overlapping spaces
    parking_spaces = remove_duplicates(parking_spaces)
    
    return parking_spaces, white_mask, combined, edges

def remove_duplicates(spaces, overlap_threshold=0.3):
    if len(spaces) == 0:
        return spaces
    
    # Sort by x coordinate
    spaces = sorted(spaces, key=lambda s: (s[1], s[0]))
    
    filtered = []
    for space in spaces:
        x1, y1, w1, h1 = space
        is_duplicate = False
        
        for existing in filtered:
            x2, y2, w2, h2 = existing
            
            # Calculate intersection over union (IoU)
            xi1, yi1 = max(x1, x2), max(y1, y2)
            xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
            
            if xi2 > xi1 and yi2 > yi1:
                intersection = (xi2 - xi1) * (yi2 - yi1)
                union = w1 * h1 + w2 * h2 - intersection
                iou = intersection / union
                
                if iou > overlap_threshold:
                    is_duplicate = True
                    break
        
        if not is_duplicate:
            filtered.append(space)
    
    return filtered

def main():
    image_path = 'sample_vid/test.png'
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return
    
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    print("Detecting parking spaces...")
    parking_spaces, white_mask, combined, edges = detect_parking_spaces(img)
    
    print(f"Found {len(parking_spaces)} parking spaces")
    posList = [(x, y) for x, y, w, h in parking_spaces]
    
    # Save the detected spaces
    with open('CarParkPos', 'wb') as f:
        pickle.dump(posList, f)
    print(f"Saved {len(posList)} parking spaces to CarParkPos")
    
    # VISUALIZATION
    display_img = img.copy()
    
    # Draw detected spaces
    for x, y, w, h in parking_spaces:
        cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Display count
    cv2.putText(display_img, f'Detected Spaces: {len(parking_spaces)}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    
    cv2.imshow("Detected Parking Spaces", display_img)
    cv2.imshow("White Lines Mask", white_mask)
    cv2.imshow("Combined Edges", combined)
    
    print("Press any key to close windows...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
