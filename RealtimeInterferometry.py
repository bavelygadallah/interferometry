# -*- coding: utf-8 -*-
#
# This file is part of the RealtimeInterferometry project
#
#
#
# Distributed under the terms of the GPL license.
# See LICENSE.txt for more info.

"""
Realtime Interferometry Analysis

Computational server for realtime interferometry. Listens to the probe camera, runs the
InterferometryModel and pushes the resulting phase maps and 1D plots to clients.

Live mode:   every new camera image is processed; parameter changes are stored and
             used from the next image on.
Paused mode: the camera is ignored; parameter changes reprocess the last image.

Threading: Tango calls this device from several threads (camera events on the event
thread, client reads/writes on request threads). None of them computes anything: they
store data/parameters and wake ONE worker thread, which does all the computation and
always works on the newest request, so requests never pile up.
"""

# PROTECTED REGION ID(RealtimeInterferometry.system_imports) ENABLED START #
import sys
sys.path.insert(0, r'Y:/project/atlas-user/tango-tools/RealtimeInterferometry/')
# PROTECTED REGION END #    //  RealtimeInterferometry.system_imports

# PyTango imports
import tango
from tango import DebugIt
from tango.server import run, Device, attribute, command, device_property
from tango import DevState, AttrWriteType
from tango import AttrQuality, DispLevel
from tango import PipeWriteType

# PROTECTED REGION ID(RealtimeInterferometry.additionnal_import) ENABLED START #
from ArchivingDevice import ArchivingDevice
import helpers as hp
from model import InterferometryModel
import numpy as np
import traceback
import threading
import time
from pathlib import Path
from datetime import datetime
# PROTECTED REGION END #    //  RealtimeInterferometry.additionnal_import

__all__ = ["RealtimeInterferometry", "main"]


class RealtimeInterferometry(ArchivingDevice):
    """
    Computational Server for realime interferometry. Listens to probe-camera, runs the InterferometryModel and pushes the resulting phase maps and 1D plots to clients.

    **Properties:**

    - Device Property
        CameraToSubscribe
            - Type:'str'
    """
    # PROTECTED REGION ID(RealtimeInterferometry.class_variable) ENABLED START #

    OUTPUTS = ("PhaseMap", "AbelROI_Image", "Z_Axis", "Phase_1D", "Density_1D")
    MIN_CROP_W, MIN_CROP_H = 128, 64    # smaller crops give no usable FFT peak
    MIN_ABEL_W = 101                    # hp.ZeroBackground reads column 100

    # ---------- called from Tango threads: store + flag, never compute ----------

    def _update(self, reload_bg=False, bg=False, plots=False, **params):
        """Store new parameters and mark what they invalidate.
        Paused: wake the worker so the last image is reprocessed now.
        Live:   don't wake it; the next camera image uses the new parameters."""
        with self._lock:
            self._p.update(params)
            self._reload_bg |= reload_bg
            self._bg_dirty |= bg or reload_bg
            self._plots_dirty |= plots
            if not self._live:
                self._wake.set()

    def image_callback(self, evt):
        """New camera image. Runs on Tango's event thread, so it only hands the image to the worker."""
        if evt.err:
            self.error_stream(f"Camera event error: {evt.errors[0].desc}")
            return
        if not self._live:
            return                                  # paused: ignore the camera
        try:
            img = self._camera_proxy.read_attribute(self._attr_name).value
            shot = int(self._camera_proxy.read_attribute('ArchivingShotNo').value)
        except Exception as ex:
            self.error_stream(f"Error reading camera image: {ex}")
            return
        if not isinstance(img, np.ndarray) or img.ndim != 2:
            return
        with self._lock:
            if not self._live:                      # paused while we were reading
                return
            if self._new_img is not None:
                self.warn_stream(f"Shot {self._new_shot} skipped: worker still busy")
            self._new_img, self._new_shot = img, shot
            self._wake.set()

    # ---------- worker thread: the only place that computes ----------

    def _worker_loop(self):
        while True:
            self._wake.wait()
            if self._stop:
                return
            try:
                self._run_once()
            except Exception as ex:
                self.error_stream(f"Processing failed: {ex}\n{traceback.format_exc()}")

    def _run_once(self):
        # 1. snapshot everything requested so far, then release the lock
        with self._lock:
            self._wake.clear()
            p = dict(self._p)
            live = self._live
            reload_bg, bg = self._reload_bg, self._bg_dirty
            plots, refresh = self._plots_dirty, self._refresh
            img, shot = self._new_img, self._new_shot
            self._reload_bg = self._bg_dirty = self._plots_dirty = self._refresh = False
            self._new_img = None

        t0 = time.perf_counter()

        # 2. background: only after a crop / FWHM / background-run change
        if bg:
            self._prepare_background(p, reload_bg)
        t1 = time.perf_counter()

        # 3. decide what needs recomputing
        if img is not None:                         # live: new camera image
            self._last_img, self._last_shot = img, shot
            new_phase = True
        else:                                       # paused: reprocess the last image
            new_phase = not live and (bg or refresh)
        new_plots = new_phase or (not live and plots)
        if not new_plots or self._last_img is None:
            return
        if not self._bg_ok:
            self.warn_stream(f"Shot {self._last_shot} not processed: no usable background")
            return

        # 4. phase map (FFTs + unwrap: the slow part)
        if new_phase:
            self.model.calculate_phase_map(self._crop(self._last_img, p['crop']))
        t2 = time.perf_counter()

        # 5. tilt correction, Abel inversion, 1D profiles
        data = self.model.subtraction_data
        if data is None or not self._abel_fits(p['abel'], data.shape):
            return
        x1, x2, ll, chw = p['abel']
        outputs = self.model.calculate_plots(laser_line=ll, channel_half_width=chw,
                                             abel_mask_x1=x1, abel_mask_x2=x2)
        if outputs is None:
            return
        t3 = time.perf_counter()

        # 6. publish: swap the whole dict at once, so a reader never mixes two shots
        self._out = {
            'phase_map': np.asarray(outputs['untilted_subtraction_data'], np.float32),
            'abel_img': np.asarray(outputs['masked_untilted_subtraction_data'], np.float32),
            'z_axis': np.asarray(outputs['z'], np.float32),
            'phase_1d': np.asarray(outputs['phase_1d'], np.float32),
            'density_1d': np.asarray(outputs['density_1d'], np.float32),
        }
        for name in self.OUTPUTS:
            self.push_data_ready_event(name, self._last_shot)
        self.info_stream(f"Shot {self._last_shot}: background {t1 - t0:.2f} s, "
                         f"phase map {t2 - t1:.2f} s, Abel/plots {t3 - t2:.2f} s")

    def _prepare_background(self, p, reload_bg):
        """Load (if needed) and prepare the background for the current crop and FWHM."""
        self._bg_ok = False
        if reload_bg:
            self._bg_mean_full = None
        try:
            if self._bg_mean_full is None:
                images = hp.loadImages_run(self._data_folder, p['bg_run'])
                if len(images) == 0:
                    raise RuntimeError(f"no images in {self._data_folder}")
                self._bg_mean_full = hp.MeanImage(images)
            self.model.set_background(self._crop(self._bg_mean_full, p['crop']))
            if len(self.model.peaks_backg) == 0:
                raise RuntimeError("no fringe peak in its FFT (dark or fringe-less run?)")
            self.model.prepare_filter_and_bg_phase(p['fwhm'])
        except Exception as ex:
            self._bg_problem = f"Background run {p['bg_run']} not usable: {ex}"
            self.error_stream(self._bg_problem)
        else:
            self._bg_ok = True
            self._bg_problem = None
        self._show_state()

    @staticmethod
    def _crop(img, crop):
        x, y, w, h = crop
        return img[y:y + h, x:x + w]

    def _abel_fits(self, abel, shape):
        x1, x2, ll, chw = abel
        h, w = shape
        if chw >= 1 and ll - chw >= 0 and ll + chw <= h and x1 >= 0 and x1 + self.MIN_ABEL_W <= x2 <= w:
            return True
        self.warn_stream(f"Abel box x {x1}-{x2}, y {ll - chw}-{ll + chw} doesn't fit the "
                         f"{w}x{h} phase map; waiting for a new AbelROI")
        return False

    def _show_state(self):
        if not self._camera_ok:
            self.set_state(DevState.FAULT)
            self.set_status(f"Not subscribed to {self.CameraToSubscribe}")
        elif self._bg_problem:
            self.set_state(DevState.ALARM)
            self.set_status(self._bg_problem)
        elif self._live:
            self.set_state(DevState.ON)
            self.set_status("Live: each new camera image is processed; changes apply from the next image")
        else:
            self.set_state(DevState.STANDBY)
            self.set_status("Paused: camera ignored; changes reprocess the last image")

    # PROTECTED REGION END #    //  RealtimeInterferometry.class_variable

    # -----------------
    # Device Properties
    # -----------------

    CameraToSubscribe = device_property(
        dtype='str',
        default_value='ettf/camera/probe-interferometer/Image',
        doc="Which camera should this server subscribe to? and which attribute?"
    )

    # ----------
    # Attributes
    # ----------

    DataFolder = attribute(dtype='str', access=AttrWriteType.READ)

    Live = attribute(dtype='bool', access=AttrWriteType.READ_WRITE,
                     doc="True: process every new camera image; changes apply to the next image. "
                         "False: ignore the camera; changes reprocess the last image.")

    # 2D Outputs
    PhaseMap = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)
    AbelROI_Image = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)

    # 1D Outputs
    Z_Axis = attribute(dtype=('float32',), max_dim_x=4000)
    Phase_1D = attribute(dtype=('float32',), max_dim_x=4000)
    Density_1D = attribute(dtype=('float32',), max_dim_x=4000)

    # Inputs
    CropROI = attribute(dtype=('int32',), max_dim_x=4, access=AttrWriteType.READ_WRITE,
                        doc="[x, y, width, height] of the analysis crop, in full-frame pixels")
    AbelROI = attribute(dtype=('int32',), max_dim_x=4, access=AttrWriteType.READ_WRITE,
                        doc="[x1, x2, laser_line, half_width] of the Abel box, in crop pixels")
    FWHM = attribute(dtype='float', access=AttrWriteType.READ_WRITE)
    BackgroundRun = attribute(dtype='int', access=AttrWriteType.READ_WRITE)

    # ---------------
    # General methods
    # ---------------

    def init_device(self):
        """Initializes the attributes and properties of the RealtimeInterferometry."""
        # PROTECTED REGION ID(RealtimeInterferometry.init_device) ENABLED START #

        ArchivingDevice.init_device(self)
        self.set_change_event("ArchivingLastShotNoSaved", True, False)
        self.set_state(DevState.INIT)

        # --- shared between Tango threads and the worker: only touch while holding _lock ---
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._live = True
        self._p = {
            'crop': (0, 0, 1800, 900),      # x, y, w, h               (full-frame px)
            'abel': (10, 1790, 340, 120),   # x1, x2, line, half-width (crop px)
            'fwhm': 15.0,
            'bg_run': 3,
        }
        self._reload_bg = True              # load the default background on the first cycle
        self._bg_dirty = True
        self._plots_dirty = False
        self._refresh = False
        self._new_img, self._new_shot = None, 0

        # --- owned by the worker thread ---
        self.model = InterferometryModel()
        self._bg_mean_full = None
        self._bg_ok = False
        self._bg_problem = "Background not loaded yet"
        self._last_img, self._last_shot = None, 0
        self._out = {
            'phase_map': np.zeros((10, 10), np.float32),
            'abel_img': np.zeros((10, 10), np.float32),
            'z_axis': np.zeros(10, np.float32),
            'phase_1d': np.zeros(10, np.float32),
            'density_1d': np.zeros(10, np.float32),
        }

        today_str = datetime.now().strftime("%Y%m%d")
        self._data_folder = rf"Y:\project\agkarsch\Electrons_Cala\{today_str}\camera\probe-interferometer" + "\\"

        for name in self.OUTPUTS:
            self.set_data_ready_event(name, True)

        self._camera_ok = False
        self._event_id = None

        self._worker = threading.Thread(target=self._worker_loop, name="interferometry-worker", daemon=True)
        self._worker.start()
        self._wake.set()                    # load the default background now, not at the first image

        # subscribe to the camera
        try:
            dev_name, self._attr_name = self.CameraToSubscribe.rsplit("/", 1)
            self._camera_proxy = tango.DeviceProxy(dev_name)
            self._event_id = self._camera_proxy.subscribe_event(
                self._attr_name,
                tango.EventType.DATA_READY_EVENT,
                self.image_callback
            )
            self._camera_ok = True
            self.info_stream(f"Subscribed to {self.CameraToSubscribe}")
        except Exception as ex:
            self.error_stream(f"Error subscribing to camera: {ex}")
        self._show_state()

        # PROTECTED REGION END #    //  RealtimeInterferometry.init_device

    def always_executed_hook(self):
        """Method always executed before any TANGO command is executed."""
        # PROTECTED REGION ID(RealtimeInterferometry.always_executed_hook) ENABLED START #
        # PROTECTED REGION END #    //  RealtimeInterferometry.always_executed_hook

    def delete_device(self):
        """Hook to delete resources allocated in init_device.

        This method allows for any memory or other resources allocated in the
        init_device method to be released.  This method is called by the device
        destructor and by the device Init command.
        """
        # PROTECTED REGION ID(RealtimeInterferometry.delete_device) ENABLED START #
        if getattr(self, "_event_id", None) is not None:
            try:
                self._camera_proxy.unsubscribe_event(self._event_id)
            except Exception:
                pass
            self._event_id = None
        if getattr(self, "_worker", None) is not None:
            self._stop = True
            self._wake.set()
            self._worker.join(timeout=10)
            self._worker = None
        # PROTECTED REGION END #    //  RealtimeInterferometry.delete_device

    # ------------------
    # Attributes methods
    # ------------------

    # --- Read methods ---
    def read_DataFolder(self):
        return self._data_folder

    def read_Live(self):
        return self._live

    # For outputs
    def read_PhaseMap(self):
        return self._out['phase_map']

    def read_AbelROI_Image(self):
        return self._out['abel_img']

    def read_Z_Axis(self):
        return self._out['z_axis']

    def read_Phase_1D(self):
        return self._out['phase_1d']

    def read_Density_1D(self):
        return self._out['density_1d']

    # For inputs
    def read_CropROI(self):
        return list(self._p['crop'])

    def read_AbelROI(self):
        return list(self._p['abel'])

    def read_FWHM(self):
        return self._p['fwhm']

    def read_BackgroundRun(self):
        return self._p['bg_run']

    # --- Write methods (store + flag only; the worker does the computing) ---
    def write_Live(self, value):
        value = bool(value)
        with self._lock:
            if value == self._live:
                return
            self._live = value
            self._new_img = None            # never process a stale frame after switching
            if not value:
                self._refresh = True        # show the last image with the current parameters
                self._wake.set()
        self._show_state()

    def write_CropROI(self, value):
        if len(value) != 4:
            raise ValueError("CropROI needs [x, y, width, height]")
        x, y, w, h = (int(v) for v in value)
        if x < 0 or y < 0 or w < self.MIN_CROP_W or h < self.MIN_CROP_H:
            raise ValueError(f"Crop [{x}, {y}, {w}, {h}] invalid "
                             f"(min size {self.MIN_CROP_W}x{self.MIN_CROP_H})")
        bg = self._bg_mean_full
        if bg is not None and (x + w > bg.shape[1] or y + h > bg.shape[0]):
            raise ValueError(f"Crop [{x}, {y}, {w}, {h}] exceeds the {bg.shape[1]}x{bg.shape[0]} image")
        self._update(bg=True, crop=(x, y, w, h))

    def write_AbelROI(self, value):
        if len(value) != 4:
            raise ValueError("AbelROI needs [x1, x2, laser_line, half_width]")
        x1, x2, ll, chw = (int(v) for v in value)
        if chw < 1 or x1 < 0 or ll - chw < 0 or x2 - x1 < self.MIN_ABEL_W:
            raise ValueError(f"Abel box x {x1}-{x2}, y {ll - chw}-{ll + chw} invalid "
                             f"(min width {self.MIN_ABEL_W})")
        self._update(plots=True, abel=(x1, x2, ll, chw))

    def write_FWHM(self, value):
        if not value > 0:
            raise ValueError("FWHM must be > 0")
        self._update(bg=True, fwhm=float(value))

    def write_BackgroundRun(self, value):
        value = int(value)
        if not any(Path(self._data_folder).glob(f'*_*_*_{value}__*.png')):
            raise ValueError(f"No images for run {value} in {self._data_folder}")
        self._update(reload_bg=True, bg_run=value)

# ----------
# Run server
# ----------

# PROTECTED REGION ID(RealtimeInterferometry.custom_code) ENABLED START #
# PROTECTED REGION END #    //  RealtimeInterferometry.custom_code


def main(args=None, **kwargs):
    """Main function of the RealtimeInterferometry module."""
    # PROTECTED REGION ID(RealtimeInterferometry.main) ENABLED START #
    return run((RealtimeInterferometry,), args=args, **kwargs)
    # PROTECTED REGION END #    //  RealtimeInterferometry.main

# PROTECTED REGION ID(RealtimeInterferometry.custom_functions) ENABLED START #
# PROTECTED REGION END #    //  RealtimeInterferometry.custom_functions


if __name__ == '__main__':
    main()