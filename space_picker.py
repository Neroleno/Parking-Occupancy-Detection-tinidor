import cv2
import pickle
import os


image_path = 'sample_vid/test.png' 


try:
    with open('CarParkPos', 'rb') as f:
        posList = pickle.load(f)
except:
    posList = []

# Box Dimensions 
width, height = 107, 48 

# Global variable to track hovered space
hovered_space = None

def mouseClick(events, x, y, flags, params):
    global hovered_space
    
    if events == cv2.EVENT_LBUTTONDOWN:
        # Add a new spot at the clicked position 
        posList.append((x, y))
        print(f"✓ Added parking space #{len(posList)} at position ({x}, {y})")
        
    elif events == cv2.EVENT_RBUTTONDOWN:
        # Check if click is inside an existing box to remove it
        removed = False
        for i in range(len(posList) - 1, -1, -1):  # Iterate backwards to avoid index issues
            x1, y1 = posList[i]
            if x1 < x < x1 + width and y1 < y < y1 + height:
                removed_pos = posList.pop(i)
                print(f"✗ Removed parking space at {removed_pos}. Remaining: {len(posList)}")
                removed = True
                break
        if not removed:
            print(f"No space found at ({x}, {y})")
    
    elif events == cv2.EVENT_MOUSEMOVE:
        # Track which space is being hovered
        hovered_space = None
        for i, pos in enumerate(posList):
            x1, y1 = pos
            if x1 < x < x1 + width and y1 < y < y1 + height:
                hovered_space = i
                break

    # Save the updated list
    with open('CarParkPos', 'wb') as f:
        pickle.dump(posList, f)

while True:
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        break
    
    # Draw all defined spots
    for idx, pos in enumerate(posList):
        x, y = pos
        
        # Highlight hovered space
        if idx == hovered_space:
            # Yellow border for hovered space
            cv2.rectangle(img, (x, y), (x + width, y + height), (0, 255, 255), 3)
            # Number label
            cv2.putText(img, f"{idx + 1}", (x + 5, y + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            # Green border for normal spaces
            cv2.rectangle(img, (x, y), (x + width, y + height), (0, 255, 0), 2)
            # Small number label
            cv2.putText(img, f"{idx + 1}", (x + 5, y + 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Display header with statistics
    cv2.rectangle(img, (0, 0), (400, 80), (0, 0, 0), -1)
    cv2.putText(img, f'Total Spaces: {len(posList)}/69', (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(img, f'Box Size: {width}x{height} | L-Click: Add | R-Click: Remove', 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Parking Space Picker", img)
    cv2.setMouseCallback("Parking Space Picker", mouseClick)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("\n✓ Quitting space picker...")
        break
    elif key == ord('c'):
        # Clear all spaces (optional)
        posList.clear()
        with open('CarParkPos', 'wb') as f:
            pickle.dump(posList, f)
        print("Cleared all spaces")

cv2.destroyAllWindows()
print(f"\n{'='*40}")
print(f"✓ Space picker closed.")
print(f"✓ Total parking spaces defined: {len(posList)}")
print(f"✓ Positions saved to: CarParkPos")
print(f"{'='*40}")