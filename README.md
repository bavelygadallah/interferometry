# Interferometry UI
A GUI and Device Server for real-time analysis of density in plasma channels.

## Preview
![Image](assets/preview.jpg)

## Requirements
* pyqtgraph
* tango

## Usage
Server is hosted on gar-ws-laka11
### Command Line for GUI
```bash
conda activate tango
python RealtimeInterferometryClient.py
```
### Windows Batch File
```bash
RealtimeInterferometryClient.bat
```

## Logo
Source is AI generated, with random search inspiration.

## Project Structure
```
RealtimeInterferometry/
├── RealtimeInterferometry.py       # Server
├── README.md                       # This file
├── RealtimeInterferometry.bat      # Windows launcher
├── RealtimeInterferometryClient.py # GUI client to server
├── model.py                        # Backend model
├── helpers.py                      # Helper functions module
├── env_create.txt                  # Required Dependencies
└── old_script/
│   ├── realtime_interferometry.py  # Old matplotlib script
│   ├── RealtimeInterferometryUI.py # Legacy UI
│   └── data/                       # Img data for Legacy UI  
└── assets/
    ├── preview.jpg                  # Screenshot
    ├── source.png                   # Logo source image
    ├── RealtimeInterferometr.png    # 512x512 production logo
    └── RealtimeInterferometry.ico   # Taskbar icon file
```

## Author
Bavely Gadallah