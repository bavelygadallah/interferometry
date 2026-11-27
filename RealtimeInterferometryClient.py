import sys
import ctypes
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore, QtGui
from pathlib import Path
from collections import deque
import time
import json
import tango

WINDOW_SIZE_X = 1600
WINDOW_SIZE_Y = 800
PROD_IMAGE = r"C:\tango-root\tangolib\tango-logos\production-png\RealtimeInterferometry.png"
pg.setConfigOptions(imageAxisOrder='row-major')

# Windows Icon
myappid = 'lmucala.interferometry'
ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)

# --- VIEW ---
class RunComboBox(QtWidgets.QComboBox):
    """Emits a signal right when the dropdown menu opens so we can refresh the run list."""
    popup = QtCore.pyqtSignal()

    def showPopup(self):
        self.popup.emit()
        super().showPopup()

class InterferometryWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Interferometry')
        self.resize(WINDOW_SIZE_X, WINDOW_SIZE_Y)

        self._general_layout = QtWidgets.QVBoxLayout()
        central_widget = QtWidgets.QWidget(self)
        central_widget.setLayout(self._general_layout)
        self.setCentralWidget(central_widget)

        # top bar layout
        top_bar = QtWidgets.QHBoxLayout()

        self.live_button = QtWidgets.QPushButton("❚❚  Pause")
        self.live_button.setCheckable(True)
        self.live_button.setChecked(True)
        self.live_button.setMinimumWidth(110)
        top_bar.addWidget(self.live_button)
        top_bar.addSpacing(20)

        top_bar.addWidget(QtWidgets.QLabel("Background Run (Finished):"))
        self.run_dropdown = RunComboBox()
        top_bar.addWidget(self.run_dropdown)
        top_bar.addSpacing(20)

        top_bar.addWidget(QtWidgets.QLabel("Channel:"))
        self.channel_dropdown = QtWidgets.QComboBox()
        self.channel_dropdown.addItems(["Upper", "Lower"])
        top_bar.addWidget(self.channel_dropdown)
        top_bar.addSpacing(20)

        top_bar.addWidget(QtWidgets.QLabel("Density History (0-99):"))
        self.history_spinbox = QtWidgets.QSpinBox()
        self.history_spinbox.setRange(0, 99)
        self.history_spinbox.setValue(4)      # Default: 4 history + 1 live
        self.history_spinbox.setMinimumWidth(50)
        top_bar.addWidget(self.history_spinbox)
        top_bar.addSpacing(20)
        
        self.status_label = QtWidgets.QLabel("● Server: Ready")
        top_bar.addWidget(self.status_label)
        top_bar.addStretch()
        self.print_button = QtWidgets.QPushButton("Print")
        self.print_button.setMinimumWidth(100)
        top_bar.addWidget(self.print_button)
        self.refresh_button = QtWidgets.QPushButton("Refresh")
        self.refresh_button.setEnabled(False)  # Enabled only when Paused
        top_bar.addWidget(self.refresh_button)

        self._general_layout.addLayout(top_bar)

        self.glw = pg.GraphicsLayoutWidget()
        self._general_layout.addWidget(self.glw)

        cmap_viridis = pg.colormap.get('viridis')
        cmap_seismic = pg.ColorMap(
            pos=[0.0, 0.25, 0.5, 0.75, 1.0],
            color=[(0, 0, 76), (0, 0, 255), (255, 255, 255), (255, 0, 0), (127, 0, 0)]
        )

        # Background (mean) Image
        self.p_backg_mean = self.glw.addPlot(row=0, col=0, title="Background Image")
        self.backg_mean_img = pg.ImageItem()
        self.backg_mean_img.setLookupTable(cmap_viridis.getLookupTable())
        self.p_backg_mean.addItem(self.backg_mean_img)

        self.p_backg_mean.setLabel('bottom', 'z [mm]')
        self.p_backg_mean.setLabel('left', 'y [mm]')
        
        self.cb_backg_mean = pg.ColorBarItem(values=(0, 4500), colorMap=cmap_viridis, interactive=False)
        self.cb_backg_mean.setImageItem(self.backg_mean_img, insert_in=self.p_backg_mean)
        self.cb_backg_mean.axis.setLabel('Counts')

        self.rect_roi = pg.ROI(
            [0, 0], 
            [1800, 900], 
            pen=pg.mkPen('y', width=2), 
            hoverPen=pg.mkPen('g', width=3), 
            movable=False,
            maxBounds=QtCore.QRectF(0, 0, 1800, 900)
        )
        self.p_backg_mean.addItem(self.rect_roi)
        h1 = self.rect_roi.addScaleHandle([1, 0], [0, 1])
        h2 = self.rect_roi.addScaleHandle([0, 1], [1, 0])
        h3 = self.rect_roi.addScaleHandle([0, 0], [1, 1])
        h4 = self.rect_roi.addScaleHandle([1, 1], [0, 0])
        h1.setCursor(QtCore.Qt.CursorShape.SizeFDiagCursor) 
        h2.setCursor(QtCore.Qt.CursorShape.SizeFDiagCursor) 
        h3.setCursor(QtCore.Qt.CursorShape.SizeBDiagCursor) 
        h4.setCursor(QtCore.Qt.CursorShape.SizeBDiagCursor)

        # Background FFT
        self.p_backg_fft = self.glw.addPlot(row=0, col=1, title="Background FFT")
        self.backg_fft_img = pg.ImageItem()
        self.backg_fft_img.setLookupTable(cmap_viridis.getLookupTable())
        self.p_backg_fft.addItem(self.backg_fft_img)
        self.p_backg_fft.setAspectLocked(True)  # so circ ROI is actually circle
        self.p_backg_fft.setLabel('bottom', 'k_z [FFT bins]')
        self.p_backg_fft.setLabel('left', 'k_y [FFT bins]')
        
        self.cb_backg_fft = pg.ColorBarItem(values=(0, 100), colorMap=cmap_viridis, interactive=False)  # arbitrary values--we set'em below
        self.cb_backg_fft.setImageItem(self.backg_fft_img, insert_in=self.p_backg_fft)
        self.cb_backg_fft.axis.setLabel('log(|FFT|²)')

        self.fft_peak_marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen('k'), brush=pg.mkBrush('k'), symbol='x')
        self.p_backg_fft.addItem(self.fft_peak_marker)
    
        self.circle_roi = pg.CircleROI([0, 0], [30, 30], pen=pg.mkPen('r', width=2), movable=False)
        ch = self.circle_roi.getHandles()[0]
        ch.setCursor(QtCore.Qt.CursorShape.SizeBDiagCursor)
        self.p_backg_fft.addItem(self.circle_roi)
        self.fwhm_label = pg.TextItem(
            text="arbitrary text..", 
            color='w', 
            anchor=(0, 0),
            fill=pg.mkBrush(0,0,0,180),
            border=pg.mkPen(color=(0,255,0,180), width=1)
        )
        self.fwhm_label.setPos(50, 35)
        self.fwhm_label.setParentItem(self.p_backg_fft) # So zooming will keep it in same pos
        self.fwhm_label.setScale(1.2)

        # Tilt-Corrected Phase Map
        self.p_phase = self.glw.addPlot(row=0, col=2, title="Tilt-Corrected Phase Map (W/ Abel Bounds)")
        self.phase_img = pg.ImageItem()
        self.phase_img.setLookupTable(cmap_seismic.getLookupTable())
        self.p_phase.addItem(self.phase_img)
        self.p_phase.setLabel('bottom', 'z [mm]')
        self.p_phase.setLabel('left', 'y [mm]')
        
        self.cb_phase = pg.ColorBarItem(values=(-1, 1), colorMap=cmap_seismic, interactive=False)
        self.cb_phase.setImageItem(self.phase_img, insert_in=self.p_phase)
        self.cb_phase.axis.setLabel('Phase [rad]')
        
        self.abel_roi = pg.ROI(
            [10, 220], 
            [1780, 240], 
            pen=pg.mkPen(color=(0, 255, 0, 255), width=2), 
            hoverPen=pg.mkPen('y', width=3),
            maxBounds=QtCore.QRectF(0, 0, 1800, 900)
        )
        self.abel_roi.handleSize = 5
        self.p_phase.addItem(self.abel_roi)
        rh1 = self.abel_roi.addScaleHandle([0, 0.5], [1, 0.5])
        rh2 = self.abel_roi.addScaleHandle([0.5, 0], [0.5, 1])
        rh3 = self.abel_roi.addScaleHandle([0.5, 1], [0.5, 0])
        rh4 = self.abel_roi.addScaleHandle([1, 0.5], [0, 0.5])
        rh1.setCursor(QtCore.Qt.CursorShape.SizeHorCursor) 
        rh2.setCursor(QtCore.Qt.CursorShape.SizeVerCursor) 
        rh3.setCursor(QtCore.Qt.CursorShape.SizeVerCursor) 
        rh4.setCursor(QtCore.Qt.CursorShape.SizeHorCursor)

        self.center_line_roi = pg.InfiniteLine(angle=0, movable=False, 
                                                       pen=pg.mkPen('g', style=QtCore.Qt.PenStyle.DashLine, width=1.2),
                                                       label='Center = {value:.0f}', 
                                                       labelOpts={
                                                           'position': 0.85, 'color': 'g', 'fill': pg.mkBrush(0, 0, 0, 150)
                                                        })
        self.p_phase.addItem(self.center_line_roi)

        self.abel_label = pg.TextItem(
            text="Arbitrary text..",
            color='w',
            anchor=(0, 1),
            fill=pg.mkBrush(0, 0, 0, 180),
            border=pg.mkPen(color=(0, 255, 0, 180), width=1)
        )
        self.abel_label.setParentItem(self.p_phase.vb)
        self.abel_label.setScale(1.1)
        self.p_phase.vb.sigResized.connect(
            lambda: self.abel_label.setPos(10, self.p_phase.vb.height() - 10)
        )   # Qt coordinates measure distance down from the top, so anchor=(0,0) at (30,35) stays
            # always there while anchor(0,1) at (10, y=vb.height()-10) differs depending on vb height

        # Zoomed Abel Bounds
        self.p_abel_roi = self.glw.addPlot(row=1, col=0, title="ROI for Abel Inversion")
        self.abel_roi_img = pg.ImageItem()
        self.abel_roi_img.setLookupTable(cmap_seismic.getLookupTable())
        self.p_abel_roi.addItem(self.abel_roi_img)
        self.p_abel_roi.setLabel('bottom', 'z [mm]')
        self.p_abel_roi.setLabel('left', 'y [mm]')
        
        self.cb_small = pg.ColorBarItem(values=(-1, 1), colorMap=cmap_seismic, interactive=False)
        self.cb_small.setImageItem(self.abel_roi_img, insert_in=self.p_abel_roi)
        self.cb_small.axis.setLabel('Phase [rad]')

        self.small_laser_line = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('lime', width=1))
        self.p_abel_roi.addItem(self.small_laser_line)

        # Center Line Phase
        self.p_phase_1d = self.glw.addPlot(row=1, col=1, title='Center Line Phase')
        self.p_phase_1d.setLabel('bottom', 'z [mm]')
        self.phase_curve = pg.PlotDataItem(pen=pg.mkPen(color=(31, 119, 180), width=3))
        self.p_phase_1d.addItem(self.phase_curve)
        self.p_phase_1d.getViewBox().invertX(True)
        self.p_phase_1d.setLabel('left', 'Phase [rad]')

        # Density Profile
        self.p_density = self.glw.addPlot(row=1, col=2, title='Density Profile')
        self.p_density.setLabel('left', 'Density [cm^-3]')
        self.p_density.setLabel('bottom', 'z [mm]')
        self.p_density.getViewBox().invertX(True)
        self.density_legend = self.p_density.addLegend(colCount=2)
        self.density_legend.anchor(itemPos=(0.5, 1), parentPos=(0.5, 1), offset=(0, -10))
        # Latest shot curve: thick, bright, drawn on top
        self.density_curve = pg.PlotDataItem(pen=pg.mkPen(color=(255, 90, 0, 255), width=3))
        self.density_curve.setZValue(100)
        self.p_density.addItem(self.density_curve)
        # Historical curves
        self.history_curves = []
        self.set_history_count(self.history_spinbox.value())    # init with default spinbox value

        for col in range(3):
            self.glw.ci.layout.setColumnPreferredWidth(col, 0)
            self.glw.ci.layout.setColumnStretchFactor(col, 1)

    def set_history_count(self, count):
        # Remove existing history curves from the plot
        for curve in self.history_curves:
            self.p_density.removeItem(curve)
        self.history_curves.clear()
        lut = pg.colormap.get('viridis').getLookupTable(0.25, 0.9, nPts=max(count, 1), alpha=False) # used for color gradient
        # Create new
        for i in range(count):
            # Recalculate alpha gradient from 50 to 140
            if count > 1:
                alpha = int(50 + (90 * i / (count - 1)))
            else:
                alpha = 140

            r, g, b = lut[i]
            curve = pg.PlotDataItem(pen=pg.mkPen(color=(r, g, b, alpha), width=1.3))
            curve.setZValue(i)
            self.p_density.addItem(curve)
            self.history_curves.append(curve)

    def set_spatial_pixel_scale(self, scale_mm):
        for plot in (self.p_backg_mean, self.p_phase, self.p_abel_roi):
            plot.getAxis('bottom').setScale(scale_mm)
            plot.getAxis('left').setScale(scale_mm)


# --- Tango Bridge ---
class TangoReceiver(QtCore.QObject):
    """Bridges the Tango network thread to the main GUI thread."""
    data_sig = QtCore.pyqtSignal(dict)
    bg_sig = QtCore.pyqtSignal(dict)
    busy_sig = QtCore.pyqtSignal(bool)

    def __init__(self, device_address):
        super().__init__()  # We are inheriting and calling super() bc pyqtsig only works inside an initialized QObject
        self.proxy = tango.DeviceProxy(device_address)
        self.folder = self.proxy.read_attribute("DataFolder").value
        self.s_pix_mm = self.proxy.read_attribute("PixelSize").value
        self.event_id = self.proxy.subscribe_event(
            "PhaseMap", # whichever event doesn't matter, they're all (e.g. Phase_1D, Density_1D, etc.) emitted at the same time.
            tango.EventType.DATA_READY_EVENT,
            self._tango_callback
        )
        self.bg_event_id = self.proxy.subscribe_event(
            "BackgroundFFT", tango.EventType.DATA_READY_EVENT, self._bg_callback
        )
        self.busy_event_id = self.proxy.subscribe_event(
            "Busy", tango.EventType.DATA_READY_EVENT, self._busy_callback
        )

    def _tango_callback(self, evt):
        if evt.err:
            print("Tango event error!")
            return
        
        outputs = {
            'phase_map': self.proxy.read_attribute('PhaseMap').value,
            'abel_img': self.proxy.read_attribute('AbelROI_Image').value,
            'z_axis': self.proxy.read_attribute('Z_Axis').value,
            'phase_1d': self.proxy.read_attribute('Phase_1D').value,
            'density_1d': self.proxy.read_attribute('Density_1D').value,
            'shot_info': self.proxy.read_attribute('ShotInfo').value
        }
        
        self.data_sig.emit(outputs)

    def _bg_callback(self, evt=None):   # Set default to None to allow bfr events
        if evt is not None and evt.err:
            print("Background Tango event error!")
            return
        
        bg_outputs = {
            'bg_img': self.proxy.read_attribute('BackgroundImage').value,
            'bg_fft': self.proxy.read_attribute('BackgroundFFT').value,
            'bg_peak': self.proxy.read_attribute('BackgroundPeak').value
        }
        self.bg_sig.emit(bg_outputs)

    def _busy_callback(self, evt):
        if evt.err:
            return
        self.busy_sig.emit(bool(evt.ctr))

# --- CONTROLLER ---
class InterferometryController:
    def __init__(self, view):
        self._view = view
        self._density_history = deque(maxlen=100)   # {'shot_info': str, 'label': str, 'z': array, 'density': array}
        
        # Connect to the computational server
        server_address = 'ettf/interferometry/plasma-density'
        self.tango_bridge = TangoReceiver(server_address)
        self.folder = self.tango_bridge.folder
        self.proxy = self.tango_bridge.proxy
        self.s_pix_mm = self.tango_bridge.s_pix_mm
        self._view.set_spatial_pixel_scale(self.s_pix_mm)

        # Connect the bridge's signal to our UI update function
        self.tango_bridge.data_sig.connect(self.update_plots)
        self.tango_bridge.bg_sig.connect(self.update_background_plots)
        self.tango_bridge.busy_sig.connect(self.update_status_label)

        # UI Immediate interactions
        self._view.print_button.clicked.connect(self.take_screenshot)
        self._view.history_spinbox.valueChanged.connect(self.history_changed)

        # Connect GUI interactions to Tango writers
        self._view.live_button.toggled.connect(self.live_button_toggled)
        self._view.run_dropdown.popup.connect(self.refresh_run_dropdown)
        self._view.run_dropdown.currentTextChanged.connect(self.run_selected)
        self._view.channel_dropdown.currentTextChanged.connect(self.channel_selected)
        self._view.refresh_button.clicked.connect(self.refresh_clicked)

        self._view.rect_roi.sigRegionChangeFinished.connect(self.crop_bounds_changed)
        self._view.circle_roi.sigRegionChangeFinished.connect(self.write_fwhm)
        self._view.abel_roi.sigRegionChangeFinished.connect(self.write_abel_bounds)

        self._view.circle_roi.sigRegionChanged.connect(self.update_fwhm_label)
        self._view.abel_roi.sigRegionChanged.connect(self.update_center_line)
        self._view.abel_roi.sigRegionChanged.connect(self.update_abel_label)

        self._initialize_startup()

        QtWidgets.QApplication.instance().aboutToQuit.connect(
            lambda: [
                self._write("Live", True),  # Server shouldn't stop archiving if gui closes on Pause
                self.proxy.unsubscribe_event(self.tango_bridge.event_id),
                self.proxy.unsubscribe_event(self.tango_bridge.bg_event_id),
                self.proxy.unsubscribe_event(self.tango_bridge.busy_event_id)
            ])

    def _initialize_startup(self):
        read = lambda name: self.proxy.read_attribute(name).value

        # Populate dropdown and select the server's current BackgroundRun on startup
        self.refresh_run_dropdown()
        current_bg_run = str(read('BackgroundRun'))
        self._view.run_dropdown.blockSignals(True)
        if self._view.run_dropdown.findText(current_bg_run) == -1:
            self._view.run_dropdown.addItem(current_bg_run)
        self._view.run_dropdown.setCurrentText(current_bg_run)
        self._view.run_dropdown.blockSignals(False)

        # intialize Upper channel dropbox
        is_upper = bool(read('UpperChannel'))
        self._view.channel_dropdown.blockSignals(True)
        self._view.channel_dropdown.setCurrentText("Upper" if is_upper else "Lower")
        self._view.channel_dropdown.blockSignals(False)

        self._write("Live", True)   # always start gui on live=True

        fwhm = read('FWHM')
        self._view.circle_roi.setSize([2 * fwhm, 2 * fwhm], finish=False)

        # Tell the server to initialize its background and send it to gui
        # (this replaces the old manual hp.loadImages_run)
        self.tango_bridge._bg_callback()    # changed _command(..) with this bc the former will have to wait until live=False

        crop_x, crop_y = read('CropX'), read('CropY')
        crop_w, crop_h = read('CropW'), read('CropH')
        
        # Yellow Box GUI origin (bottom-left) Y calculation
        # gui_y = image_height - server_y, server_bottom_edge = server_top_edge + roi_height
        # -> gui_bottom_edge = image_height - server_top_edge - roi_height
        img = self._view.backg_mean_img.image
        h_full = img.shape[0] if img is not None else 900
        gui_crop_y = max(0, h_full - crop_y - crop_h)

        self._view.rect_roi.setPos([crop_x, gui_crop_y], finish=False)
        self._view.rect_roi.setSize([crop_w, crop_h], finish=False)
        self._view.p_phase.setRange(xRange=(0, crop_w), yRange=(0, crop_h), padding=0)

        # Green Box GUI calculation
        ll, chw = read('LaserLine'), read('ChannelHalfWidth')
        x1, x2 = read('AbelMaskX1'), read('AbelMaskX2')
        gui_ll = crop_h - ll
        gui_abel_y = gui_ll - chw

        self._view.abel_roi.setPos([x1, gui_abel_y], finish=False)
        self._view.abel_roi.setSize([x2 - x1, 2 * chw], finish=False)

        self.update_fwhm_label()
        self.update_center_line()
        self.update_abel_label()

        # Get the density history from the server so it survives GUI restarts
        for entry in json.loads(read('DensityHistory')):
            label = entry['shot_info'].split('|')[1].strip() if '|' in entry['shot_info'] else entry['shot_info']
            self._density_history.append({'shot_info': entry['shot_info'], 'label': label,
                                          'z': np.array(entry['z']), 'density': np.array(entry['density'])})
        self._redraw_density_history()
        # We only read density history on init and we build it manually in gui so reading the full 100 deque isn't done
        # on every shot, which is compute consuming.

    # --- WRITING TO SERVER ---
    def live_button_toggled(self, live):
        self._write("Live", live)
        self._view.live_button.setText("❚❚  Pause" if live else "▶  Play")
        self._view.refresh_button.setEnabled(not live)
        if not live:
            # Just switched to Paused: reprocess the last image with current GUI parameters.
            # Important bc if camera stopped firing, changed gui interactions, then paused, the
            # calculations won't be processed as they're delegated to new, unreceived, image.
            self._command("ReprocessNewImage")

    def refresh_run_dropdown(self):
        finished_runs = self.proxy.read_attribute("FinishedRuns").value
        if finished_runs is None:
            finished_runs = []

        existing = {self._view.run_dropdown.itemText(i) for i in range(self._view.run_dropdown.count())}
        
        # Populate the dropdown
        self._view.run_dropdown.blockSignals(True)  # so that changing the dropdown doesn't emit signal to run_selected
        for run in finished_runs:
            if str(run) not in existing:
                self._view.run_dropdown.addItem(str(run))
        self._view.run_dropdown.blockSignals(False)

    def run_selected(self, run_str):
        if not run_str:
            return
        
        self._write("BackgroundRun", int(run_str))
        self._command("ReprocessNewImage")

    def channel_selected(self, text):
        is_upper = (text == "Upper")
        self._write("UpperChannel", is_upper)
        self._command("ReprocessPlots")

    def refresh_clicked(self):
        self._command("RefreshLastImage")

    def crop_bounds_changed(self):
        rx = max(0, int(self._view.rect_roi.pos().x()))
        ry = max(0, int(self._view.rect_roi.pos().y()))
        rw = int(self._view.rect_roi.size().x())
        rh = int(self._view.rect_roi.size().y())

        # Yellow ROI server origin y calculation
        img = self._view.backg_mean_img.image
        h_full = img.shape[0] if img is not None else 900
        server_ry = max(0, h_full - rh - ry)

        # Fix abel roi size in case yellow roi is too small
        abel_pos = self._view.abel_roi.pos()
        abel_size = self._view.abel_roi.size()

        new_abel_w = max(2, min(int(abel_size.x()), rw))
        new_abel_h = max(2, min(int(abel_size.y()), rh))
        new_abel_x = min(max(0, int(abel_pos.x())), rw - new_abel_w)
        new_abel_y = min(max(0, int(abel_pos.y())), rh - new_abel_h)

        self._view.abel_roi.setPos([new_abel_x, new_abel_y], finish=False)
        self._view.abel_roi.setSize([new_abel_w, new_abel_h], finish=False)

        ui_channel_half_width = int(new_abel_h / 2)
        ui_mask_x1 = new_abel_x
        ui_mask_x2 = new_abel_x + new_abel_w
        gui_center_y = new_abel_y + ui_channel_half_width
        server_laser_line = int(rh - gui_center_y)
        
        self._write_multiple([
            ("CropX", rx),
            ("CropY", server_ry),
            ("CropW", rw),
            ("CropH", rh),
            ("LaserLine", server_laser_line),
            ("ChannelHalfWidth", ui_channel_half_width),
            ("AbelMaskX1", ui_mask_x1),
            ("AbelMaskX2", ui_mask_x2)
        ])

        self.update_center_line()
        self.update_abel_label()

        self._command("ReprocessNewImage")

    def write_fwhm(self):
            ui_fwhm = self._view.circle_roi.size().x() / 2
            self._write("FWHM", float(ui_fwhm))
            self._command("ReprocessNewImage")

    def write_abel_bounds(self):
        img = self._view.phase_img.image
        crop_h = img.shape[0] if img is not None else self.proxy.read_attribute('CropH').value

        roi_pos = self._view.abel_roi.pos()
        roi_size = self._view.abel_roi.size()
        
        ui_channel_half_width = max(1, int(roi_size.y() / 2))
        ui_mask_x1 = max(0, int(roi_pos.x()))
        ui_mask_x2 = int(roi_pos.x() + roi_size.x())
        ui_laser_line = roi_pos.y() + ui_channel_half_width
        server_laser_line = int(crop_h - ui_laser_line)

        self._write_multiple([
            ("LaserLine", server_laser_line),
            ("ChannelHalfWidth", ui_channel_half_width),
            ("AbelMaskX1", ui_mask_x1),
            ("AbelMaskX2", ui_mask_x2)
        ])

        self._command("ReprocessPlots")
        
    # Helpers
    def _command(self, cmd_name):
            # In Play mode, don't force a reprocess; the next shot will use the new attributes.
            # In Pause mode, trigger the reprocess command on the last image
            if self._view.live_button.isChecked():
                return
            try:
                self.proxy.command_inout(cmd_name)
            except tango.DevFailed as e:
                print(f"Command {cmd_name} failed: {e.args[0].desc}")

    def _write(self, name, value):
            try:
                self.proxy.write_attribute(name, value)
            except tango.DevFailed as e:
                print(f"Writing {name}={value} failed: {e.args[0].desc}")
    
    def _write_multiple(self, name_val_tuples_list):
        try:
            self.proxy.write_attributes(name_val_tuples_list)
        except tango.DevFailed as e:
            print(f"Writing multiple attributes failed: {e.args[0].desc}")

    def _redraw_density_history(self):
        self._view.density_legend.clear()
        # check if density_history is populated first, otherwise latest below will give IndexError
        # this would happen if user changed spinbox bfr there are any density plots
        if not self._density_history:
            return
        num_hist = len(self._density_history) - 1

        # Hide unused history curves when fewer than self._view.history_spinbox.value() shots have arrived
        for idx, curve in enumerate(self._view.history_curves):
            # Calculate index offset to push newest history to highest opacity slot
            hist_idx = idx - (len(self._view.history_curves) - num_hist)
            if hist_idx >= 0:
                item = self._density_history[hist_idx]
                curve.setData(x=item['z'], y=item['density'])
                # Only legend oldest shot and latest shot bc legend gets too big
                if idx == 0 or hist_idx == 0:   # first shown slot = oldest shot on screen
                    self._view.density_legend.addItem(curve, item['label'])
            else:
                curve.clear()

        # Plot latest shot on top
        latest = self._density_history[-1]
        self._view.density_curve.setData(x=latest['z'], y=latest['density'])
        self._view.density_legend.addItem(self._view.density_curve, f"★ {latest['label']}")

    # --- GUI IMMEDIATE CHANGES ---
    def update_center_line(self):
        roi_pos = self._view.abel_roi.pos()
        roi_size = self._view.abel_roi.size()
        center_y = int(roi_pos.y() + (roi_size.y() / 2))
        self._view.center_line_roi.setPos(center_y)
        self._view.center_line_roi.label.setFormat(f"Laser line = {center_y * self.s_pix_mm:.2f} mm ({center_y:.0f} px)")

    def update_fwhm_label(self):
        ui_fwhm = self._view.circle_roi.size().x() / 2
        self._view.fwhm_label.setText(f"FWHM = {ui_fwhm:.2f} px")

    def update_abel_label(self):
        roi_pos = self._view.abel_roi.pos()
        roi_size = self._view.abel_roi.size()
        x1, x2 = roi_pos.x(), roi_pos.x() + roi_size.x()
        y1, y2 = roi_pos.y(), roi_pos.y() + roi_size.y()
        self._view.abel_label.setText(
            f"Abel x: {x1 * self.s_pix_mm:.2f} - {x2 * self.s_pix_mm:.2f} mm\n"
            f"Abel y: {y1 * self.s_pix_mm:.2f} - {y2 * self.s_pix_mm:.2f} mm"
        )

    def take_screenshot(self):
        try:    
            current_date = Path(self.folder).parent.parent.name
            gui_name = "Interferometry" 

            save_dir = Path(self.folder).parents[1] / "gui_screenshots" / gui_name
            save_dir.mkdir(parents=True, exist_ok=True) 

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.png"
            filepath = str(save_dir / filename)

            window_image = self._view.grab()

            clipboard = QtWidgets.QApplication.clipboard()
            clipboard.setPixmap(window_image)
            window_image.save(filepath, "PNG")

            QtWidgets.QMessageBox.information(
                self._view, 
                "Screenshot Saved", 
                f"Image copied to clipboard and saved to:\n.../{current_date}/.../{filename}"
            )
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self._view,
                "Error",
                f"Could not save the screenshot!\nError: {e}"
            )

    def history_changed(self, count):
        # Storage is fixed at 100 shots; the spinbox only changes how many curves are shown
        self._view.set_history_count(count)
        self._redraw_density_history()

    # --- READING FROM SERVER ---
    def update_plots(self, outputs):
        phase_map = np.flip(outputs['phase_map'], axis=0)
        self._view.phase_img.setImage(phase_map)
        vmin_phase, vmax_phase = np.nanmin(phase_map), np.nanmax(phase_map)
        self._view.phase_img.setLevels([vmin_phase, vmax_phase])
        self._view.cb_phase.setLevels((vmin_phase, vmax_phase))
        self._view.p_phase.setLimits(xMin=0, xMax=phase_map.shape[1], yMin=0, yMax=phase_map.shape[0])
        self._view.abel_roi.maxBounds = QtCore.QRectF(0, 0, phase_map.shape[1], phase_map.shape[0])
        
        abel_img = np.flip(outputs['abel_img'], axis=0)
        self._view.abel_roi_img.setImage(abel_img)
        vmin_small, vmax_small = np.nanmin(abel_img), np.nanmax(abel_img)
        self._view.abel_roi_img.setLevels([vmin_small, vmax_small])
        self._view.cb_small.setLevels((vmin_small, vmax_small))
        ah, aw = abel_img.shape
        self._view.p_abel_roi.setLimits(xMin=0, xMax=aw, yMin=0, yMax=ah)
        self._view.p_abel_roi.setRange(xRange=(0, aw), yRange=(0, ah), padding=0)
        self._view.small_laser_line.setPos(ah / 2.0)
        
        self._view.phase_curve.setData(x=outputs['z_axis'], y=outputs['phase_1d'])

        # Density plotting
        shot_info = outputs['shot_info']
        self._view.p_density.setTitle(shot_info)
        short_label = shot_info.split('|')[1].strip() if '|' in shot_info else shot_info    # Label "Shot X"
        entry = {
            'shot_info': shot_info,
            'label': short_label,
            'z': outputs['z_axis'],
            'density': outputs['density_1d']
        }
        # If same shot (ROI changed in pause mode), update the latest entry in-place, else append new shot
        if len(self._density_history) > 0 and self._density_history[-1]['shot_info'] == shot_info:
            self._density_history[-1] = entry
        else:
            self._density_history.append(entry)
        self._redraw_density_history()

    def update_background_plots(self, bg_outputs):
        bg_img = np.flip(bg_outputs['bg_img'], axis=0)
        self._view.backg_mean_img.setImage(bg_img)
        vmin_bg, vmax_bg = np.nanmin(bg_img), 4500  # set max to 4500 manually bc max is typically much higher and you won't see a thing.
        self._view.backg_mean_img.setLevels([vmin_bg, vmax_bg])
        self._view.cb_backg_mean.setLevels((vmin_bg, vmax_bg))
        h, w = bg_img.shape
        self._view.p_backg_mean.setLimits(xMin=0, xMax=w, yMin=0, yMax=h)
        self._view.rect_roi.maxBounds = QtCore.QRectF(0, 0, w, h)
        
        backg_fft = np.flip(bg_outputs['bg_fft'], axis=0)
        self._view.backg_fft_img.setImage(backg_fft)
        vmin_fft, vmax_fft = np.nanmin(backg_fft), np.nanmax(backg_fft)
        self._view.backg_fft_img.setLevels([vmin_fft, vmax_fft])
        self._view.cb_backg_fft.setLevels((vmin_fft, vmax_fft))
        fh, fw = backg_fft.shape
        self._view.p_backg_fft.setLimits(xMin=0, xMax=fw, yMin=0, yMax=fh)

        peaks = bg_outputs['bg_peak']
        if len(peaks) < 2:
            self._view.fft_peak_marker.setData([], [])
            return

        peak_x, peak_y = peaks[0], peaks[1]
        exact_x, exact_y = peak_x + 0.5, peak_y + 0.5   # so spot is not on top-left corner of pixel but middle

        gui_peak_y = fh - exact_y
        self._view.fft_peak_marker.setData([exact_x], [gui_peak_y])
        radius = self._view.circle_roi.size().x() / 2
        self._view.circle_roi.setPos([exact_x - radius, gui_peak_y - radius], finish=False)  # circ_roi pos is bottom-left

        # resize backgroundFFT image
        center_x, center_y = fw / 2, fh / 2
        dx = abs(center_x - exact_x) * 2 + radius   # The *2 is just a padding
        dy = abs(center_y - gui_peak_y) * 2 + radius
        self._view.p_backg_fft.setRange(xRange=(center_x - dx, center_x + dx), yRange=(center_y - dy, center_y + dy), padding=0)

    def update_status_label(self, is_busy):
        if is_busy:
            self._view.status_label.setText("⏳ Server: Calculating...")
        else:
            self._view.status_label.setText("● Server: Ready")

def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(QtGui.QIcon(PROD_IMAGE))
    window = InterferometryWindow() 
    window.show()

    controller = InterferometryController(view=window) 
    
    sys.exit(app.exec())

if __name__ == '__main__':
    main()