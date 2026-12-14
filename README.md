# 6WD Agricultural Weed Detection Rover (YOLOv8 + ExG Validation)

A low-cost, 6WD robotic platform featuring **decoupled Bluetooth teleoperation** and **real-time edge-to-host YOLOv8 weed detection**, validated quantitatively using the **Excess Green Index (ExG)**.


<img width="3968" height="2976" alt="IMG_20260331_200227_717" src="https://github.com/user-attachments/assets/908f5788-2e6c-4a3e-94fa-ab6632f7834d" />


## System Architecture

To eliminate onboard GPU costs and isolate drive latency from vision inference, the system splits control and perception across two independent wireless links:

1. **Teleoperation Loop (Control):** Operator Smartphone $\xrightarrow{\text{Bluetooth (HC-05)}}$ Arduino Uno $\rightarrow$ L298N Driver $\rightarrow$ 6WD DC Motors
2. **Perception Loop (Vision):** Rover-Mounted Android Phone (IP Webcam) $\xrightarrow{\text{Local Hotspot (TCP/IP)}}$ Linux Laptop (OpenCV + YOLOv8 `best.pt`)

## Key Highlights
* **Custom-Trained YOLOv8 Model:** Trained on 220 annotated agricultural weed/crop images (154 train / 44 val / 22 test) and validated on 32 field samples captured onboard with zero false positives on bare soil.
* **Real-Time Frame Optimization:** Processes every 3rd frame resized to `640x480` over a low-buffer OpenCV stream (`CAP_PROP_BUFFERSIZE = 1`) for smooth CPU inference.
* **Quantitative ExG Post-Processing:** Includes `make_graph.py` to compute normalized Excess Green Index ($ExG = 2G - R - B$) across captured frames and benchmark detection confidence against vegetative thresholds.

## Repository Structure
* `vision/detect_weeds.py` — Live IP camera stream ingestion, YOLOv8 inference, and interactive frame capture (`c` to save annotated frame, `q` to quit).
* `vision/make_graph.py` — Post-processing pipeline generating sequential $ExG$ scatter plots against dynamic dataset thresholds.
* `weights/best.pt` — Custom-trained YOLOv8 weights.
* `dataset/` — Sample field validation images and dataset split documentation.
* `docs/Project_Report.pdf` — Full technical report and experimental methodology.

## Quickstart & Launch Commands

### 1. First-Time Environment Setup
Clone the repository, create a Python virtual environment, and install the required dependencies:

```bash
git clone [https://github.com/keera21/6wd-weed-detection-rover.git](https://github.com/keera21/6wd-weed-detection-rover.git)
cd 6wd-weed-detection-rover
python3 -m venv rover_env
source rover_env/bin/activate
pip install -r requirements.txt
