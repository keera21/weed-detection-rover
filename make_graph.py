import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Setup paths
folder_path = 'collected_weeds'
if not os.path.exists(folder_path):
    print(f"Error: Could not find the '{folder_path}' folder.")
    exit()

image_files = sorted([f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png'))])

if len(image_files) == 0:
    print("No images found! Go drive the rover and press 'c' to capture some weeds first.")
    exit()

# 2. Analyze the images
packet_numbers = []
exg_values = []

print("Analyzing rover image data...")
for i, filename in enumerate(image_files):
    # The "Packet Number" is just the image sequence number
    packet_number = i + 1 
    
    img_path = os.path.join(folder_path, filename)
    img = cv2.imread(img_path)
    
    # Resize to speed up calculation
    img = cv2.resize(img, (320, 240))
    
    # Convert from BGR (OpenCV default) to RGB, then to float for math
    img_float = np.float32(img) / 255.0
    b, g, r = cv2.split(img_float)
    
    # Calculate Excess Green Index (ExG)
    exg = 2 * g - r - b
    
    # Get the average "Greenness" of the central area
    avg_exg = np.mean(exg)
    
    packet_numbers.append(packet_number)
    exg_values.append(avg_exg)

# 3. Create the Academic Graph
plt.figure(figsize=(10, 6))

plt.plot(packet_numbers, exg_values, marker='o', linestyle='', color='#0055A4', 
         markersize=10, markeredgewidth=2, markerfacecolor='none', label='ExG (RGB Greenness)')

threshold = np.mean(exg_values)
plt.hlines(threshold, xmin=min(packet_numbers), xmax=max(packet_numbers), 
           colors='black', linestyles='solid', linewidth=3, label='Calibration Threshold')

for i in range(len(packet_numbers)):
    if exg_values[i] > threshold:
        plt.axvspan(packet_numbers[i] - 0.5, packet_numbers[i] + 0.5, color='lightgreen', alpha=0.4)

# 4. Format to match research standards
plt.title('Rover Vision Data: Excess Green Index (ExG) vs. Capture Sequence', fontsize=14)
plt.xlabel('Packet Number (Image Capture Sequence)', fontsize=12)
plt.ylabel('Index Value (ExG)', fontsize=12)

plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.minorticks_on()
plt.legend(loc='upper right')
plt.tight_layout()

# ---------------------------------------------------------
# 5. SAVE DIRECTLY TO A DEDICATED FOLDER
# ---------------------------------------------------------
graph_folder = 'research_graphs'
if not os.path.exists(graph_folder):
    os.makedirs(graph_folder)

# Create a unique filename based on the number of images analyzed
output_filename = os.path.join(graph_folder, f'rover_exg_graph_{len(image_files)}_samples.png')
plt.savefig(output_filename, dpi=300)
print(f"✅ Success! Graph securely saved to: {output_filename}")

# Show the graph on screen
plt.show()
