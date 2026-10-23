import sys
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore

import tango
import helpers as hp
from model import InterferometryModel

SERVER_ADDRESS = 'ettf/interferometry/plasma'
WINDOW_SIZE_X = 1600
WINDOW_SIZE_Y = 800
MIN_CROP_W, MIN_CROP_H = 128, 64    # must match the server
MIN_ABEL_W = 101                    # must match the server
pg.setConfigOptions(imageAxisOrder='row-major')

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
        self.setWindowTitle('Real-time Interferometry Analysis')
        self.resize(WINDOW_SIZE_X, WINDOW_SIZE_Y)

        self._general_layout = QtWidgets.QVBoxLayout()
        central_widget = QtWidgets.QWidget(self)
        central_widget.setLayout(self._general_layout)
        self.setCentralWidget(central_widget)

        top_bar = QtWidgets.QHBoxLayout()
        self.live_button = QtWidgets.QPushButton()
        self.live_button.setCheckable(True)          # checked = live
        self.live_button.setMinimumWidth(110)
        top_bar.addWidget(self.live_button)
        top_bar.addSpacing(20)
        top_bar.addWidget(QtWidgets.QLabel("Background Run (Finished):"))
        self.run_dropdown = RunComboBox()
        top_bar.addWidget(self.run_dropdown)
        top_bar.addSpacing(20)
        self.shot_label = QtWidgets.QLabel("Shot: –")
        top_bar.addWidget(self.shot_label)
        top_bar.addStretch()
        self._general_layout.addLayout(top_bar)

        self.glw = pg.GraphicsLayoutWidget()
        self._general_layout.addWidget(self.glw)

        self.glw.ci.layout.setColumnStretchFactor(0, 1)
        self.glw.ci.layout.setColumnStretchFactor(1, 1)
        self.glw.ci.layout.setColumnStretchFactor(2, 1)

        cmap_viridis = pg.colormap.get('viridis', source='matplotlib')
        cmap_seismic = pg.colormap.get('seismic', source='matplotlib')

        # Background (mean) Image
        self.p_backg_mean = self.glw.addPlot(row=0, col=0, title="Background Image")
        self.backg_mean_img = pg.ImageItem()
        self.backg_mean_img.setLookupTable(cmap_viridis.getLookupTable())
        self.p_backg_mean.addItem(self.backg_mean_img)
        self.p_backg_mean.getViewBox().invertY(True)

        self.cb_backg_mean = pg.ColorBarItem(values=(0, 4500), colorMap=cmap_viridis, interactive=False)    # arbitrary values; they'll be set later
        self.cb_backg_mean.setImageItem(self.backg_mean_img, insert_in=self.p_backg_mean)

        self.rect_roi = pg.ROI([0, 0], [1800, 900], pen=pg.mkPen('y', width=2), hoverPen=pg.mkPen('g', width=3), movable=False) # pos and size arbitrary; they'll be set later
        self.p_backg_mean.addItem(self.rect_roi)
        h1 = self.rect_roi.addScaleHandle([1, 0], [0, 1])
        h2 = self.rect_roi.addScaleHandle([0, 1], [1, 0])
        h3 = self.rect_roi.addScaleHandle([0, 0], [1, 1])
        h4 = self.rect_roi.addScaleHandle([1, 1], [0, 0])
        h1.setCursor(QtCore.Qt.CursorShape.SizeBDiagCursor)
        h2.setCursor(QtCore.Qt.CursorShape.SizeBDiagCursor)
        h3.setCursor(QtCore.Qt.CursorShape.SizeFDiagCursor)
        h4.setCursor(QtCore.Qt.CursorShape.SizeFDiagCursor)

        # Background FFT
        self.p_backg_fft = self.glw.addPlot(row=0, col=1, title="Background FFT")
        self.backg_fft_img = pg.ImageItem()
        self.backg_fft_img.setLookupTable(cmap_viridis.getLookupTable())
        self.p_backg_fft.addItem(self.backg_fft_img)
        self.p_backg_fft.setAspectLocked(True)
        self.p_backg_fft.getViewBox().invertY(True)
        self.p_backg_fft.setXRange(830, 1130, padding=0)     # Start background FFT image zoomed-in
        self.p_backg_fft.setYRange(460, 720, padding=0)

        self.cb_backg_fft = pg.ColorBarItem(values=(0, 100), colorMap=cmap_viridis, interactive=False)
        self.cb_backg_fft.setImageItem(self.backg_fft_img, insert_in=self.p_backg_fft)

        self.fft_peak_marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen('k'), brush=pg.mkBrush('k'), symbol='x')
        self.p_backg_fft.addItem(self.fft_peak_marker)

        self.circle_roi = pg.CircleROI([0, 0], [30, 30], pen=pg.mkPen('r', width=2), movable=False)
        ch = self.circle_roi.getHandles()[0]
        ch.setCursor(QtCore.Qt.CursorShape.SizeFDiagCursor)
        self.p_backg_fft.addItem(self.circle_roi)
        self.fwhm_label = pg.TextItem(text="arbitrary text..", color='r', anchor=(0, 0))
        self.fwhm_label.setPos(40, 35)
        self.fwhm_label.setParentItem(self.p_backg_fft)
        self.fwhm_label.setScale(1.2)

        # Tilt-Corrected Phase Map
        self.p_phase = self.glw.addPlot(row=0, col=2, title="Tilt-corrected phase map (Abel bounds)")
        self.phase_img = pg.ImageItem()
        self.phase_img.setLookupTable(cmap_seismic.getLookupTable())
        self.p_phase.addItem(self.phase_img)
        self.p_phase.getViewBox().invertY(True)

        self.cb_phase = pg.ColorBarItem(values=(-1, 1), colorMap=cmap_seismic, interactive=False)
        self.cb_phase.setImageItem(self.phase_img, insert_in=self.p_phase)

        self.abel_roi = pg.ROI([10, 220], [1800, 240], pen=pg.mkPen(color=(0, 255, 0, 150), width=2), hoverPen=pg.mkPen('y', width=3))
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

        self.abel_label = pg.TextItem(text="", color='g', anchor=(0, 1))
        self.abel_label.setParentItem(self.p_phase.vb)
        self.abel_label.setScale(1.1)
        self.p_phase.vb.sigResized.connect(
            lambda: self.abel_label.setPos(10, self.p_phase.vb.height() - 10)
        )

        self.center_line_roi = pg.InfiniteLine(angle=0, movable=False,
                                               pen=pg.mkPen('g', style=QtCore.Qt.PenStyle.DashLine, width=1.2),
                                               label='Center = {value:.0f}',
                                               labelOpts={'position': 0.85, 'color': 'g'})
        self.p_phase.addItem(self.center_line_roi)

        # Abel Bounds
        self.p_abel_roi = self.glw.addPlot(row=1, col=0, title="ROI for Abel inversion")
        self.abel_roi_img = pg.ImageItem()
        self.abel_roi_img.setLookupTable(cmap_seismic.getLookupTable())
        self.p_abel_roi.addItem(self.abel_roi_img)
        self.p_abel_roi.getViewBox().invertY(True)

        self.cb_small = pg.ColorBarItem(values=(-1, 1), colorMap=cmap_seismic, interactive=False)   # arbitrary values too
        self.cb_small.setImageItem(self.abel_roi_img, insert_in=self.p_abel_roi)

        self.small_laser_line = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('lime', width=1))
        self.p_abel_roi.addItem(self.small_laser_line)

        # Center Line Phase
        self.p_phase_1d = self.glw.addPlot(row=1, col=1, title='Center line Phase')
        self.p_phase_1d.setLabel('bottom', 'z [mm]')
        self.phase_curve = pg.PlotDataItem(pen=pg.mkPen(color=(31, 119, 180), width=3))
        self.p_phase_1d.addItem(self.phase_curve)
        self.p_phase_1d.getViewBox().invertX(True)

        # Density Profile
        self.p_density = self.glw.addPlot(row=1, col=2, title='Density Profile')
        self.p_density.setLabel('left', 'Density [cm^-3]')
        self.p_density.setLabel('bottom', 'z [mm]')
        self.density_curve = pg.PlotDataItem(pen=pg.mkPen(color=(31, 119, 180), width=3))
        self.p_density.addItem(self.density_curve)
        self.p_density.getViewBox().invertX(True)

    def set_live_ui(self, live):
        """The button shows what clicking it will do."""
        self.live_button.setText("❚❚  Pause" if live else "▶  Play")


# --- Tango Bridge ---
class TangoReceiver(QtCore.QObject):
    """Bridges the background Tango network thread to the PyQt main GUI thread."""
    data_sig = QtCore.pyqtSignal(dict)
    OUTPUT_ATTRS = {'PhaseMap': 'phase_map', 'AbelROI_Image': 'abel_img', 'Z_Axis': 'z_axis',
                    'Phase_1D': 'phase_1d', 'Density_1D': 'density_1d'}

    def __init__(self, device_address):
        super().__init__()
        self.proxy = tango.DeviceProxy(device_address)
        self.folder = self.proxy.read_attribute("DataFolder").value
        # Subscribe to only one output as the master trigger, the rest have the same trigger
        self.event_id = self.proxy.subscribe_event(
            "PhaseMap",
            tango.EventType.DATA_READY_EVENT,
            self._tango_callback
        )

    def _tango_callback(self, evt):
        if evt.err:
            print(f"Tango event error: {evt.errors[0].desc}")
            return
        try:
            values = self.proxy.read_attributes(list(self.OUTPUT_ATTRS))   # one round trip
        except tango.DevFailed as e:
            print(f"Reading results failed: {e.args[0].desc}")
            return
        outputs = {key: v.value for key, v in zip(self.OUTPUT_ATTRS.values(), values)}
        outputs['shot'] = evt.ctr               # the server pushes the shot number as the counter
        self.data_sig.emit(outputs)             # queued to the GUI thread


# --- CONTROLLER ---
class InterferometryController:
    def __init__(self, view):
        self._view = view
        v = self._view

        # Connect to the computational server
        self.tango_bridge = TangoReceiver(SERVER_ADDRESS)
        self.proxy = self.tango_bridge.proxy
        self.folder = self.tango_bridge.folder
        self.bg_mean_full = None

        # Server -> GUI
        self.tango_bridge.data_sig.connect(self.update_plots)

        # GUI -> server
        v.live_button.toggled.connect(self.on_live_toggled)
        v.run_dropdown.popup.connect(self.refresh_run_dropdown)
        v.run_dropdown.textActivated.connect(self.on_run_selected)
        v.rect_roi.sigRegionChangeFinished.connect(self.on_crop_changed)
        v.circle_roi.sigRegionChangeFinished.connect(self.on_fwhm_changed)
        v.abel_roi.sigRegionChangeFinished.connect(self.on_abel_changed)

        # Labels while dragging
        v.circle_roi.sigRegionChanged.connect(self.update_fwhm_label)
        v.abel_roi.sigRegionChanged.connect(self.update_center_line)
        v.abel_roi.sigRegionChanged.connect(self.update_abel_label)

        self._initialize_startup()

        QtWidgets.QApplication.instance().aboutToQuit.connect(
            lambda: self.proxy.unsubscribe_event(self.tango_bridge.event_id))

    # --- STARTUP: mirror the server (the GUI can open while the server is already running) ---
    def _initialize_startup(self):
        v = self._view
        read = lambda name: self.proxy.read_attribute(name).value
        cx, cy, cw, ch = (int(c) for c in read('CropROI'))
        x1, x2, ll, chw = (int(a) for a in read('AbelROI'))
        fwhm = read('FWHM')
        bg_run = read('BackgroundRun')
        live = bool(read('Live'))

        # Background image (local copy, only used for the two background panels)
        if not self._load_local_background(bg_run):
            self._set_background_image(np.zeros((cy + ch, cx + cw), np.float32))   # placeholder until a run is picked

        # ROIs
        v.rect_roi.setPos([cx, cy], finish=False)
        v.rect_roi.setSize([cw, ch], finish=False)
        v.p_phase.setRange(xRange=(0, cw), yRange=(0, ch), padding=0)
        v.circle_roi.setSize([2 * fwhm, 2 * fwhm], finish=False)   # positioned in show_background_fft()
        v.abel_roi.setPos([x1, ll - chw], finish=False)
        v.abel_roi.setSize([x2 - x1, 2 * chw], finish=False)
        v.small_laser_line.setPos(chw)
        if self._fit_abel_roi(cw, ch):          # repair out-of-range values stored on the server
            self.on_abel_changed()

        self.show_background_fft()
        self.update_fwhm_label()
        self.update_center_line()
        self.update_abel_label()

        # Run dropdown shows the server's current background run
        self.refresh_run_dropdown()
        combo = v.run_dropdown
        combo.blockSignals(True)
        if combo.findText(str(bg_run)) == -1:
            combo.addItem(str(bg_run))
        combo.setCurrentText(str(bg_run))
        combo.blockSignals(False)

        # Play/Pause button shows the server's current mode
        v.live_button.blockSignals(True)
        v.live_button.setChecked(live)
        v.live_button.blockSignals(False)
        v.set_live_ui(live)

    # --- LOCAL BACKGROUND (display only) ---
    def _set_background_image(self, img):
        v = self._view
        self.bg_mean_full = img
        v.backg_mean_img.setImage(img)
        vmin, vmax = float(np.min(img)), 4500
        v.backg_mean_img.setLevels([vmin, vmax])
        v.cb_backg_mean.setLevels((vmin, vmax))
        h, w = img.shape
        v.p_backg_mean.setLimits(xMin=0, xMax=w, yMin=0, yMax=h)
        v.rect_roi.maxBounds = QtCore.QRectF(0, 0, w, h)

    def _load_local_background(self, run):
        images = hp.loadImages_run(self.folder, run)
        if len(images) == 0:
            print(f"No images for background run {run} in {self.folder}")
            return False
        self._set_background_image(hp.MeanImage(images))
        return True

    def _crop_from_roi(self):
        """Integer crop [x, y, w, h] from the yellow ROI, clipped to the image."""
        p, s = self._view.rect_roi.pos(), self._view.rect_roi.size()
        H, W = self.bg_mean_full.shape
        x0, y0 = max(0, int(p.x())), max(0, int(p.y()))
        x1, y1 = min(W, int(p.x() + s.x())), min(H, int(p.y() + s.y()))
        return x0, y0, x1 - x0, y1 - y0

    def show_background_fft(self):
        v = self._view
        x, y, w, h = self._crop_from_roi()
        crop = self.bg_mean_full[y:y + h, x:x + w]
        if w < MIN_CROP_W or h < MIN_CROP_H or np.ptp(crop) == 0:
            v.fft_peak_marker.setData([], [])
            return                              # too small, or the flat placeholder: nothing to show

        backg_fft, peaks = InterferometryModel.compute_background_fft(crop)
        v.backg_fft_img.setImage(backg_fft)
        vmin, vmax = float(np.min(backg_fft)), float(np.max(backg_fft))
        v.backg_fft_img.setLevels([vmin, vmax])
        v.cb_backg_fft.setLevels((vmin, vmax))
        fh, fw = backg_fft.shape
        v.p_backg_fft.setLimits(xMin=0, xMax=fw, yMin=0, yMax=fh)

        if len(peaks) == 0:
            v.fft_peak_marker.setData([], [])
            return
        peak_y, peak_x = peaks[0]
        v.fft_peak_marker.setData([peak_x], [peak_y])
        r = v.circle_roi.size().x() / 2
        v.circle_roi.setPos([peak_x - r, peak_y - r], finish=False)

    # --- GUI -> SERVER. The server decides: live = keep for the next image, paused = reprocess now ---
    def _write(self, name, value):
        try:
            self.proxy.write_attribute(name, value)
            return True
        except tango.DevFailed as e:
            print(f"Writing {name}={value} failed: {e.args[0].desc}")
            return False

    def on_live_toggled(self, live):
        if self._write("Live", live):
            self._view.set_live_ui(live)
        else:                                   # server refused: put the button back
            self._view.live_button.blockSignals(True)
            self._view.live_button.setChecked(not live)
            self._view.live_button.blockSignals(False)

    def refresh_run_dropdown(self):
        finished_runs = hp.get_finished_runs(self.folder)
        existing = {self._view.run_dropdown.itemText(i) for i in range(self._view.run_dropdown.count())}
        self._view.run_dropdown.blockSignals(True)
        for r in finished_runs:
            if str(r) not in existing:
                self._view.run_dropdown.addItem(str(r))
        self._view.run_dropdown.blockSignals(False)

    def on_run_selected(self, run_str):
        if not run_str:
            return
        run = int(run_str)
        if self._write("BackgroundRun", run) and self._load_local_background(run):
            self.show_background_fft()

    def on_crop_changed(self):
        x, y, w, h = self._crop_from_roi()
        if w < MIN_CROP_W or h < MIN_CROP_H:
            print(f"Crop {w}x{h} too small (min {MIN_CROP_W}x{MIN_CROP_H}); not sent")
            return
        if not self._write("CropROI", [x, y, w, h]):
            return
        self.show_background_fft()
        if self._fit_abel_roi(w, h):            # keep the Abel box inside the new crop
            self.on_abel_changed()

    def on_fwhm_changed(self):
        self._write("FWHM", float(self._view.circle_roi.size().x() / 2))

    def _abel_params(self):
        p, s = self._view.abel_roi.pos(), self._view.abel_roi.size()
        chw = max(1, int(s.y() / 2))
        return max(0, int(p.x())), int(p.x() + s.x()), int(p.y()) + chw, chw

    def on_abel_changed(self):
        x1, x2, ll, chw = self._abel_params()
        self._view.small_laser_line.setPos(chw)
        self._write("AbelROI", [x1, x2, ll, chw])

    def _fit_abel_roi(self, w, h):
        """Clamp the Abel ROI inside the w x h phase map. Returns True if it had to change."""
        roi = self._view.abel_roi
        p, s = roi.pos(), roi.size()
        x1 = min(max(0.0, p.x()), w - MIN_ABEL_W)
        y1 = min(max(0.0, p.y()), h - 2)
        x2 = min(max(x1 + MIN_ABEL_W, p.x() + s.x()), w)
        y2 = min(max(y1 + 2, p.y() + s.y()), h)
        roi.maxBounds = QtCore.QRectF(0, 0, w, h)
        changed = (x1, y1, x2 - x1, y2 - y1) != (p.x(), p.y(), s.x(), s.y())
        if changed:
            roi.setPos([x1, y1], finish=False)
            roi.setSize([x2 - x1, y2 - y1], finish=False)
        return changed

    # --- SERVER -> GUI (triggered by the data-ready event) ---
    @staticmethod
    def _levels(arr):
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return -1.0, 1.0
        lo, hi = float(finite.min()), float(finite.max())
        return (lo, hi) if hi > lo else (lo - 1.0, lo + 1.0)

    def update_plots(self, outputs):
        v = self._view

        # Phase Map
        phase_map = outputs['phase_map']
        v.phase_img.setImage(phase_map)
        lv = self._levels(phase_map)
        v.phase_img.setLevels(lv)
        v.cb_phase.setLevels(lv)
        v.p_phase.setLimits(xMin=0, xMax=phase_map.shape[1], yMin=0, yMax=phase_map.shape[0])

        # Abel ROI
        abel_img = outputs['abel_img']
        v.abel_roi_img.setImage(abel_img)
        lv = self._levels(abel_img)
        v.abel_roi_img.setLevels(lv)
        v.cb_small.setLevels(lv)
        v.p_abel_roi.setLimits(xMin=0, xMax=abel_img.shape[1], yMin=0, yMax=abel_img.shape[0])

        # 1D Plots
        z = outputs['z_axis']
        v.phase_curve.setData(x=z, y=outputs['phase_1d'])
        v.density_curve.setData(x=z, y=outputs['density_1d'])

        v.shot_label.setText(f"Shot: {outputs['shot']}")

    # --- LABELS ---
    def update_center_line(self):
        roi_pos = self._view.abel_roi.pos()
        roi_size = self._view.abel_roi.size()
        center_y = int(roi_pos.y() + (roi_size.y() / 2))
        self._view.center_line_roi.setPos(center_y)
        self._view.center_line_roi.label.setFormat(f"Laser line = {center_y:.0f} px")

    def update_fwhm_label(self):
        ui_fwhm = self._view.circle_roi.size().x() / 2
        self._view.fwhm_label.setText(f"FWHM = {ui_fwhm:.2f} px")

    def update_abel_label(self):
        roi_pos = self._view.abel_roi.pos()
        roi_size = self._view.abel_roi.size()
        x1, x2 = roi_pos.x(), roi_pos.x() + roi_size.x()
        y1, y2 = roi_pos.y(), roi_pos.y() + roi_size.y()
        w, h = roi_size.x(), roi_size.y()
        self._view.abel_label.setText(
            f"Abel x: {x1:.0f} – {x2:.0f} px\n"
            f"Abel y: {y1:.0f} – {y2:.0f} px\n"
            f"Size: {w:.0f} × {h:.0f} px"
        )

def main():
    app = QtWidgets.QApplication(sys.argv)
    window = InterferometryWindow()
    window.show()

    controller = InterferometryController(view=window)

    sys.exit(app.exec())

if __name__ == '__main__':
    main()