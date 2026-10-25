# -*- coding: utf-8 -*-
#
# This file is part of the RealtimeInterferometry project
#
# Distributed under the terms of the GPL license.
# See LICENSE.txt for more info.

"""
Realtime Interferometry Analysis

Computational Server for realtime interferometry. Listens to probe-camera, runs the
InterferometryModel and pushes the resulting phase maps and 1D plots to clients.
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
from datetime import datetime
# PROTECTED REGION END #    //  RealtimeInterferometry.additionnal_import

__all__ = ["RealtimeInterferometry", "main"]


class RealtimeInterferometry(ArchivingDevice):
    """
    Computational Server for realtime interferometry. Listens to probe-camera, runs the
    InterferometryModel and pushes the resulting phase maps and 1D plots to clients.
    """
    # PROTECTED REGION ID(RealtimeInterferometry.class_variable) ENABLED START #
    def _set_background(self, bg_run, run_wrong, crop_box, fwhm):
        if run_wrong or self._bg_mean_full is None:
            bg_images = hp.loadImages_run(self._data_folder, bg_run)
            if len(bg_images) == 0:
                self.error_stream(f"No images found for run {bg_run}")
                return
            self._bg_mean_full = hp.MeanImage(bg_images)

        self.model.set_background(self._crop(self._bg_mean_full, crop_box))
        if len(self.model.peaks_backg) == 0:
            self.error_stream(f"Run {bg_run} has no FFT fringe peak (dark run?)")
            return
        self.model.prepare_filter_and_bg_phase(fwhm)

    @staticmethod
    def _crop(img, crop_box):
        cx, cy, cw, ch = crop_box
        return img[cy:cy + ch, cx:cx + cw]

    def _process(self, laser_line, ch_half_width, mask_x1, mask_x2):
        """Helper func that calculates output data and pushes, using provided parameters."""
        shot = int(self._camera_proxy.read_attribute('ArchivingShotNo').value)

        if getattr(self.model, 'subtraction_data', None) is None:
            return

        outputs = self.model.calculate_plots(
            laser_line=laser_line,
            channel_half_width=ch_half_width,
            abel_mask_x1=mask_x1,
            abel_mask_x2=mask_x2
        )
        if outputs is None:
            return

        self.output_data['phase_map'] = outputs['untilted_subtraction_data']
        self.output_data['abel_img'] = outputs['masked_untilted_subtraction_data']
        self.output_data['z_axis'] = outputs['z']
        self.output_data['phase_1d'] = outputs['phase_1d']
        self.output_data['density_1d'] = outputs['density_1d']

        for name in ("PhaseMap", "AbelROI_Image", "Z_Axis", "Phase_1D", "Density_1D"):
            self.push_data_ready_event(name, shot)

    def _process_plots(self):
        """Fast Abel ROI updates (skips phase map FFTs)"""
        with self._calc_lock:

            with self._param_lock:
                ll = self._laser_line
                chw = self._channel_half_width
                ax1 = self._abel_mask_x1
                ax2 = self._abel_mask_x2
        try:
            self._process(ll, chw, ax1, ax2)
        except Exception as ex:
            self.error_stream(f"Error in abel plots: {ex}\n{traceback.format_exc()}")

    def _process_new_image(self, img_data):
        """Full pipeline = new image or Crop/FWHM/Run change"""
        with self._calc_lock:
            
            with self._param_lock:
                bg_wrong = self._bg_wrong
                run_wrong = self._run_wrong
                fwhm_wrong = self._fwhm_wrong

                self._bg_wrong = False
                self._run_wrong = False
                self._fwhm_wrong = False

                crop_box = (self._crop_x, self._crop_y, self._crop_w, self._crop_h)
                fwhm = self._fwhm
                bg_run = self._bg_run

                ll = self._laser_line
                chw = self._channel_half_width
                ax1 = self._abel_mask_x1
                ax2 = self._abel_mask_x2

            try:
                if bg_wrong or run_wrong:
                    self._set_background(bg_run, run_wrong, crop_box, fwhm)
                elif fwhm_wrong:
                    # Only FWHM changed -> skip set_background FFT and only update filter + bg phase
                    if len(self.model.peaks_backg) > 0:
                        self.model.prepare_filter_and_bg_phase(fwhm)

                if getattr(self.model, 'unwrap_background', None) is None:
                    # TODO: add error_stream w/ shot no?
                    return

                self.model.calculate_phase_map(self._crop(img_data, crop_box))
                self._process(ll, chw, ax1, ax2)
            except Exception as ex:
                self.error_stream(f"Error in new image analysis: {ex}\n{traceback.format_exc()}")

    @DebugIt()
    def image_callback(self, evt):
        """Triggered when camera has a new image."""
        if evt.err:
            self.error_stream(f"Camera event error: {evt.err}")
            return
        if not self._live:
            return  # Paused mode: ignore camera shots
            # TODO: Add refresh to check for last image when on pause:
            # TODO: run, shot and time on density p
            # TODO: flip array not pg

        try:
            img_data = self._camera_proxy.read_attribute(self._attr_name).value
            if not isinstance(img_data, np.ndarray) or img_data.ndim != 2:
                # TODO: add error_stream w/ shot no?
                return
            self._last_img = img_data

            # If server is still busy calculating the previous shot, skip this frame so shots never pile up
            if self._calc_lock.locked():
                return

            self._process_new_image(img_data)
        except Exception as ex:
            self.error_stream(f"Error reading camera image: {ex}\n{traceback.format_exc()}")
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
    Live = attribute(dtype='bool', access=AttrWriteType.READ_WRITE)

    # 2D Outputs
    PhaseMap = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)
    AbelROI_Image = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)

    # 1D Outputs
    Z_Axis = attribute(dtype=('float32',), max_dim_x=4000)
    Phase_1D = attribute(dtype=('float32',), max_dim_x=4000)
    Density_1D = attribute(dtype=('float32',), max_dim_x=4000)

    # Inputs
    CropX = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    CropY = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    CropW = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    CropH = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    LaserLine = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    ChannelHalfWidth = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    AbelMaskX1 = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    AbelMaskX2 = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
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

        # init starting params
        self._crop_x, self._crop_y = 0, 0
        self._crop_w, self._crop_h = 1800, 900
        self._laser_line = 340
        self._channel_half_width = 120
        self._abel_mask_x1 = 10
        self._abel_mask_x2 = 1790
        self._fwhm = 15.0
        self._bg_run = 3
        self._live = True

        # init internal memory for outputs
        self.output_data = {
            'phase_map': np.zeros((10, 10)),
            'abel_img': np.zeros((10, 10)),
            'z_axis': np.zeros(10),
            'phase_1d': np.zeros(10),
            'density_1d': np.zeros(10)
        }
        
        self._param_lock = threading.Lock()
        self._calc_lock = threading.Lock()

        # flags for calculations
        self._bg_wrong = False
        self._fwhm_wrong = False
        self._run_wrong = False
        self._bg_mean_full = None
        self._last_img = None

        today_str = datetime.now().strftime("%Y%m%d")
        # self._data_folder = rf"Y:\project\agkarsch\Electrons_Cala\{today_str}\camera\probe-interferometer" + "\\"
        self._data_folder = rf"Y:\project\agkarsch\Electrons_Cala\20261022\camera\probe-interferometer" + "\\"

        self.model = InterferometryModel()
        try:
            self._run_wrong = True
            self._set_background(self._bg_run, True, (self._crop_x, self._crop_y, self._crop_w, self._crop_h), self._fwhm)
            self.info_stream("Background images loaded successfully.")
        except Exception as e:
            self.error_stream(f"Failed to load background images: {e}")

        # broadcasting outputs
        for name in ("PhaseMap", "AbelROI_Image", "Phase_1D", "Density_1D", "Z_Axis"):
            self.set_data_ready_event(name, True)

        # subscribe to the camera
        try:
            dev_name, self._attr_name = self.CameraToSubscribe.rsplit("/", 1)
            self._camera_proxy = tango.DeviceProxy(dev_name)

            self._event_id = self._camera_proxy.subscribe_event(
                self._attr_name,
                tango.EventType.DATA_READY_EVENT,
                self.image_callback
            )
            self.info_stream(f"Subscribed to {self.CameraToSubscribe}")
            self.set_state(DevState.ON)
        except Exception as ex:
            self.error_stream(f"Error subscribing to camera: {ex}")
            self.set_state(DevState.FAULT)

        # PROTECTED REGION END #    //  RealtimeInterferometry.init_device

    def always_executed_hook(self):
        """Method always executed before any TANGO command is executed."""
        # PROTECTED REGION ID(RealtimeInterferometry.always_executed_hook) ENABLED START #
        # PROTECTED REGION END #    //  RealtimeInterferometry.always_executed_hook

    def delete_device(self):
        """Hook to delete resources allocated in init_device."""
        # PROTECTED REGION ID(RealtimeInterferometry.delete_device) ENABLED START #
        if getattr(self, "_event_id", None) is not None:
            try:
                self._camera_proxy.unsubscribe_event(self._event_id)
            except Exception:
                pass
            self._event_id = None
        # PROTECTED REGION END #    //  RealtimeInterferometry.delete_device

    # --------
    # Commands
    # --------
    @command
    def ReprocessNewImage(self):
        """Re-run analysis on the last camera image"""
        if self._last_img is not None:
            threading.Thread(target=self._process_new_image, args=(self._last_img,), daemon=True).start()

    @command
    def ReprocessPlots(self):
        """Re-run only the Abel/plot step on the last phase map (Abel box changes)."""
        if self._last_img is not None:
            threading.Thread(target=self._process_plots, daemon=True).start()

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
        return self.output_data['phase_map']

    def read_AbelROI_Image(self):
        return self.output_data['abel_img']

    def read_Z_Axis(self):
        return self.output_data['z_axis']

    def read_Phase_1D(self):
        return self.output_data['phase_1d']

    def read_Density_1D(self):
        return self.output_data['density_1d']

    # For inputs
    def read_CropX(self):
        return self._crop_x

    def read_CropY(self):
        return self._crop_y

    def read_CropW(self):
        return self._crop_w

    def read_CropH(self):
        return self._crop_h

    def read_LaserLine(self):
        return self._laser_line

    def read_ChannelHalfWidth(self):
        return self._channel_half_width

    def read_AbelMaskX1(self):
        return self._abel_mask_x1

    def read_AbelMaskX2(self):
        return self._abel_mask_x2

    def read_FWHM(self):
        return self._fwhm

    def read_BackgroundRun(self):
        return self._bg_run

    # --- Write methods ---
    def write_Live(self, value):
        self._live = bool(value)

    def write_CropX(self, value):
        with self._param_lock:
            self._crop_x = value
            self._bg_wrong = True

    def write_CropY(self, value):
        with self._param_lock:
            self._crop_y = value
            self._bg_wrong = True

    def write_CropW(self, value):
        with self._param_lock:
            self._crop_w = value
            self._bg_wrong = True

    def write_CropH(self, value):
        with self._param_lock:
            self._crop_h = value
            self._bg_wrong = True

    def write_LaserLine(self, value):
        with self._param_lock:
            self._laser_line = value

    def write_ChannelHalfWidth(self, value):
        with self._param_lock:
            self._channel_half_width = value

    def write_AbelMaskX1(self, value):
        with self._param_lock:
            self._abel_mask_x1 = value

    def write_AbelMaskX2(self, value):
        with self._param_lock:
            self._abel_mask_x2 = value

    def write_FWHM(self, value):
        with self._param_lock:
            self._fwhm = value
            self._fwhm_wrong = True

    def write_BackgroundRun(self, value):
        with self._param_lock:
            self._bg_run = value
            self._run_wrong = True


def main(args=None, **kwargs):
    """Main function of the RealtimeInterferometry module."""
    # PROTECTED REGION ID(RealtimeInterferometry.main) ENABLED START #
    return run((RealtimeInterferometry,), args=args, **kwargs)
    # PROTECTED REGION END #    //  RealtimeInterferometry.main


if __name__ == '__main__':
    main()