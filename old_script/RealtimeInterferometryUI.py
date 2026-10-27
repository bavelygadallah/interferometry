import sys
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore

import helpers as hp
from model import InterferometryModel

FOLDER = 'Y:\\project\\atlas-user\\tango-tools\\RealtimeInterferometry\\data\\'
WINDOW_SIZE_X = 1600
WINDOW_SIZE_Y = 800
pg.setConfigOptions(imageAxisOrder='row-major')

# --- VIEW ---
class InterferometryWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Static Interferometry Analysis')
        self.resize(WINDOW_SIZE_X, WINDOW_SIZE_Y)

        self._general_layout = QtWidgets.QVBoxLayout()
        central_widget = QtWidgets.QWidget(self)
        central_widget.setLayout(self._general_layout)
        self.setCentralWidget(central_widget)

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
        
        self.cb_backg_fft = pg.ColorBarItem(values=(0, 100), colorMap=cmap_viridis, interactive=False)  # arbitrary values too?
        self.cb_backg_fft.setImageItem(self.backg_fft_img, insert_in=self.p_backg_fft)

        self.fft_peak_marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen('k'), brush=pg.mkBrush('k'), symbol='x')
        self.p_backg_fft.addItem(self.fft_peak_marker)
    
        self.circle_roi = pg.CircleROI([0, 0], [30, 30], pen=pg.mkPen('r', width=2), movable=False) # original script had starting FWHM = 15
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
        
        self.cb_phase = pg.ColorBarItem(values=(-1, 1), colorMap=cmap_seismic, interactive=False)  # arbitrary values too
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

        self.abel_label = pg.TextItem(text="arbitrary text.. ", color='g', anchor=(0, 0))
        self.abel_label.setPos(40, 35)
        self.abel_label.setParentItem(self.p_phase)
        self.abel_label.setScale(1.2)
        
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
        # self.p_abel_roi.getViewBox().setMaximumHeight(240)
        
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


# --- CONTROLLER ---
class InterferometryController:
    def __init__(self, view, model):
        self._view = view
        self._model = model
        
        self.bg_mean_full = None
        self.current_img_data_full = None

        self._view.rect_roi.sigRegionChangeFinished.connect(self.big_roi_changed)
        self._view.circle_roi.sigRegionChangeFinished.connect(self.runPipeline)
        self._view.abel_roi.sigRegionChangeFinished.connect(self.update_abel_and_plots)

        self._view.circle_roi.sigRegionChanged.connect(self.update_fwhm_label)
        self._view.abel_roi.sigRegionChanged.connect(self.update_center_line)
        self._view.abel_roi.sigRegionChanged.connect(self.update_abel_label)

        self._initialize_startup()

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
        self._view.abel_label.setText(f"Abel x bounds: {roi_pos.x():.2f} - {roi_pos.x() + roi_size.x():.2f} px\n"
        f"Abel y bounds: {roi_pos.y():.2f} - {roi_pos.y() + roi_size.y():.2f} px\n"
        f"Abel size: ({roi_size.x():.2f},{roi_size.y():.2f}) px")

    def _initialize_startup(self):
        bg_images = hp.loadImages_run(FOLDER, 3)
        self.bg_mean_full = hp.MeanImage(bg_images)
        
        if self.bg_mean_full is None:
            print("Background images not found.")
            return
        
        self._view.backg_mean_img.setImage(self.bg_mean_full)
        
        vmin_bg = np.min(self.bg_mean_full)
        vmax_bg = np.max(4500)  # Set it manually because the native max is too high to see anything
        self._view.backg_mean_img.setLevels([vmin_bg, vmax_bg])
        self._view.cb_backg_mean.setLevels((vmin_bg, vmax_bg))
        
        h, w = self.bg_mean_full.shape
        self._view.p_backg_mean.setLimits(xMin=0, xMax=w, yMin=0, yMax=h)
        
        self._view.rect_roi.setPos([0, 0])
        self._view.rect_roi.setSize([w, h])

        # Original script had starting laser line at 340 and width 240
        # self._view.abel_roi.setRegion([220, 460])
        self.update_center_line()
        self.update_abel_label()

        fileList, initial_data = hp.loadcurrImage(FOLDER)
        self.current_img_data_full = initial_data

        self.big_roi_changed()

    def big_roi_changed(self):
        if self.bg_mean_full is None:
            return
        # Plotting Background FFT Image
        rx = max(0, int(self._view.rect_roi.pos().x()))
        ry = max(0, int(self._view.rect_roi.pos().y()))
        rw = int(self._view.rect_roi.size().x())
        rh = int(self._view.rect_roi.size().y())

        cropped_bg = self.bg_mean_full[ry:ry+rh, rx:rx+rw]

        backg_fft, peaks  = self._model.prepare_background(cropped_bg)
        self._view.backg_fft_img.setImage(backg_fft)

        vmin_fft = np.min(backg_fft)
        vmax_fft = np.max(backg_fft)
        self._view.backg_fft_img.setLevels([vmin_fft, vmax_fft])
        self._view.cb_backg_fft.setLevels((vmin_fft, vmax_fft))
        
        fft_h, fft_w = backg_fft.shape
        self._view.p_backg_fft.setLimits(xMin=0, xMax=fft_w, yMin=0, yMax=fft_h)

        # Setting up Circle ROI
        ui_fwhm = self._view.circle_roi.size().x() / 2
        peak_y, peak_x = peaks[0, 0], peaks[0, 1]
        self._view.fft_peak_marker.setData([peak_x], [peak_y])
        radius = ui_fwhm
        self._view.circle_roi.setPos([peak_x - radius, peak_y - radius])

        self.runPipeline()

    def runPipeline(self):
        ui_fwhm = self._view.circle_roi.size().x() / 2
        if self.current_img_data_full is None or ui_fwhm == 0: 
            return

        rx = max(0, int(self._view.rect_roi.pos().x()))
        ry = max(0, int(self._view.rect_roi.pos().y()))
        rw = int(self._view.rect_roi.size().x())
        rh = int(self._view.rect_roi.size().y())
        cropped_data = self.current_img_data_full[ry:ry+rh, rx:rx+rw]

        # Execute phase extraction and update abel ROI and 1D plots
        # Separated to two funcs as phase extraction is heavy
        self._model.calculate_phase_map(cropped_data, ui_fwhm)
        self.update_abel_and_plots()
    
    def update_abel_and_plots(self):
        roi_pos = self._view.abel_roi.pos()
        roi_size = self._view.abel_roi.size()
        
        ui_channel_half_width = max(1, int(roi_size.y() / 2))
        ui_laser_line = int(roi_pos.y() + ui_channel_half_width)
        ui_mask_x1 = max(0, int(roi_pos.x()))
        ui_mask_x2 = int(roi_pos.x() + roi_size.x())

        self._view.small_laser_line.setPos(ui_channel_half_width)

        outputs = self._model.calculate_plots(
            laser_line=ui_laser_line,
            channel_half_width=ui_channel_half_width,
            abel_mask_x1=ui_mask_x1,
            abel_mask_x2=ui_mask_x2
        )

        if outputs is None: 
            return

        # Phase Map
        phase_map = outputs['untilted_subtraction_data']
        self._view.phase_img.setImage(phase_map)
        vmin_phase, vmax_phase = np.nanmin(phase_map), np.nanmax(phase_map)
        self._view.phase_img.setLevels([vmin_phase, vmax_phase])
        self._view.cb_phase.setLevels((vmin_phase, vmax_phase))
        self._view.p_phase.setLimits(xMin=0, xMax=phase_map.shape[1], yMin=0, yMax=phase_map.shape[0])

        # Abel ROI Bounds
        abel_roi_img = outputs['masked_untilted_subtraction_data']
        self._view.abel_roi_img.setImage(abel_roi_img)
        vmin_small, vmax_small = np.nanmin(abel_roi_img), np.nanmax(abel_roi_img)
        self._view.abel_roi_img.setLevels([vmin_small, vmax_small])
        self._view.cb_small.setLevels((vmin_small, vmax_small))
        self._view.p_abel_roi.setLimits(xMin=0, xMax=abel_roi_img.shape[1], yMin=0, yMax=abel_roi_img.shape[0])

        # 1D Plots
        self._view.phase_curve.setData(x=outputs['z'], y=outputs['phase_1d'])
        self._view.density_curve.setData(x=outputs['z'], y=outputs['density_1d'])

def main():
    app = QtWidgets.QApplication(sys.argv)
    
    model = InterferometryModel() 
    window = InterferometryWindow()
    window.show()
    
    controller = InterferometryController(view=window, model=model)
    
    sys.exit(app.exec())

if __name__ == '__main__':
    main()