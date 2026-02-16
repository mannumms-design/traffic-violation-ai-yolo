# Intelligent Traffic Violation Detection System (YOLO11)

## Overview
An AI-powered traffic violation detection system using YOLO11 (Ultralytics) to detect vehicles in real-time video streams.

## Features
- Vehicle detection (Car, Bus, Truck, Motorcycle)
- Red light violation detection logic
- Automatic violation snapshot saving
- Modular architecture
- Real-time processing with OpenCV

## Tech Stack
- YOLO11 (Ultralytics)
- Python
- OpenCV
- NumPy

## Project Structure
traffic-violation-ai/
│
├── main.py
├── violation_logic.py
├── requirements.txt
├── output/
└── README.md

## How to Run

1. Create virtual environment
2. Install dependencies

pip install -r requirements.txt

3. Add traffic.mp4 file in root directory

4. Run

python main.py

Press 'Q' to exit.

## Future Enhancements
- Object tracking (DeepSORT)
- Helmet detection
- Azure Blob Storage integration
- SQL logging
- Power BI dashboard
