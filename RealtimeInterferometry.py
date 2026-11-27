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
import sys, os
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
import json
from collections import deque
import traceback
import threading
from datetime import datetime
from Archiver import MultiFileArchiver, SingleFileArchiver
# PROTECTED REGION END #    //  RealtimeInterferometry.additionnal_import

__all__ = ["RealtimeInterferometry", "main"]


class RealtimeInterferometry(ArchivingDevice):
    """
    Computational Server for realtime interferometry. Listens to probe-camera, runs the
    InterferometryModel and pushes the resulting phase maps and 1D plots to clients.
    """
    # PROTECTED REGION ID(RealtimeInterferometry.class_variable) ENABLED START #
    # ----BACKEND----
    # Helpers
    def _set_busy(self, is_busy):
        self._busy = is_busy
        self.push_data_ready_event("Busy", 1 if is_busy else 0)

    @staticmethod
    def _crop(img, crop_box):
        cx, cy, cw, ch = crop_box
        return img[cy:cy + ch, cx:cx + cw]

    def _process(self, laser_line, ch_half_width, mask_x1, mask_x2, upper, archive=False):
            """Helper func that calculates output data and pushes using provided parameters then
            starts archiving thread"""
            shot = self._archShotNo
    
            if getattr(self.model, 'subtraction_data', None) is None:
                self.error_stream(f"Subtraction Data is None in shot no {shot} -- plots weren't updated.")
                return
    
            outputs = self.model.calculate_plots(
                laser_line=laser_line,
                channel_half_width=ch_half_width,
                abel_mask_x1=mask_x1,
                abel_mask_x2=mask_x2,
                upper=upper
            )
            if outputs is None:
                self.warn_stream(f"Abel ROI produced an empty slice on shot {shot} -- plots weren't updated.")
                return
    
            self.output_data['phase_map'] = outputs['untilted_subtraction_data']
            self.output_data['abel_img'] = outputs['masked_untilted_subtraction_data']
            self.output_data['z_axis'] = outputs['z']
            self.output_data['phase_1d'] = outputs['phase_1d']
            self.output_data['density_1d'] = outputs['density_1d']
            self.output_data['shot_info'] = self._last_shot_info

            entry = (self._last_shot_info, outputs['z'].copy(), outputs['density_1d'].copy())  # copy is necessary: 
            # density_1d is a row view of the full 2D n_e_data array; without the copy, 100 stored rows would keep 100 full 2D arrays.

            # If same shot (ROI changed in pause mode), update the latest entry in-place, else append new shot
            if self._density_history and self._density_history[-1][0] == entry[0]:
                self._density_history[-1] = entry
            else:
                self._density_history.append(entry)
    
            for name in ("PhaseMap", "AbelROI_Image", "Z_Axis", "Phase_1D", "Density_1D", 'ShotInfo'):
                self.push_data_ready_event(name, shot)

            # Start archiving thread
            if archive and self._shotevent_set:
                s = self.read_PixelSize()
                mm = lambda px: f"{px * s}"
                with self._param_lock:
                    h_full = self._bg_mean_full.shape[0]
                    meta_values = [     # immutables collected in a list so subsequent calcs won't change what's passed in archive_worker
                    self.dev_state(),
                    self._bg_run,
                    mm(self._crop_x),
                    mm(h_full - self._crop_y - self._crop_h),   # _crop_y from bottom edge, like the GUI
                    mm(self._crop_w),
                    mm(self._crop_h),
                    self._fwhm,                                 # stays px (FFT bins), like the GUI label
                    mm(self._crop_h - laser_line),              # = gui "Laser line"
                    mm(ch_half_width),
                    mm(mask_x1),
                    mm(mask_x2),
                    upper,
                    s
                ]
                self._start_archive_worker(outputs['z'], outputs['density_1d'], meta_values)
                self._shotevent_set = False

            if archive and self._shotevent_set:
                with self._param_lock:   
                    meta_values = [     # immutables collected in a list so subsequent calcs won't change what's passed in archive_worker
                    self.dev_state(),
                    self._bg_run,
                    self._crop_x,
                    self._crop_y,
                    self._crop_w,
                    self._crop_h,
                    self._fwhm,
                    laser_line,
                    ch_half_width,
                    mask_x1,
                    mask_x2,
                    upper
                ]
                self._start_archive_worker(outputs['z'], outputs['density_1d'], meta_values)
                self._shotevent_set = False

    # Calculation and Proxy Interaction Functions
    def _set_background(self, bg_run, run_wrong, crop_box, fwhm):
        """Averages bg run images for the chosen run, sets up their FFT, prepares the gaussian
        filter and bg phase for new image phase calculation and bg subtraction"""
        if run_wrong or self._bg_mean_full is None:
            bg_images = hp.loadImages_run(self._data_folder, bg_run)
            if len(bg_images) == 0:
                self.error_stream(f"No images found for run {bg_run}")
                return
            self._bg_mean_full = hp.MeanImage(bg_images)

        self.model.set_background(self._crop(self._bg_mean_full, crop_box))

        self.output_data['bg_img'] = self._bg_mean_full
        self.output_data['bg_fft'] = self.model.backg_fft
        if len(self.model.peaks_backg) == 0:
            self.output_data['bg_peak'] = np.array([], dtype=int)
            self.push_data_ready_event("BackgroundFFT", bg_run) # second arg is just a counter for data_ready and doesn't matter for bg
            self.error_stream(f"Run {bg_run} has no FFT fringe peak (dark run?)")
            return
        self.output_data['bg_peak'] = np.array([self.model.peaks_backg[0, 1], self.model.peaks_backg[0, 0]], dtype=int)
        self.push_data_ready_event("BackgroundFFT", bg_run)
        
        self.model.prepare_filter_and_bg_phase(fwhm)

    def _process_new_image(self, img_data):
        """Full pipeline: new image or Crop/FWHM/Run change"""
        with self._calc_lock:   # calc lock so new img callbacks don't start while processing images
            self._set_busy(True)
            try:    # put a try-finally block so set_busy goes back to False even if err occurs
                while True:
                    # copy I/O params locally to not hold the the main gui param-writing thread
                    # and lock to not allow writing while copying locally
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
                        live_mode = self._live
                        upper = self._upper_channel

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

                        # check if we actually have a laser image to do phase maps on (c.f. ReprocessNewImage)
                        if img_data is None:
                            # No image yet (e.g. startup): break cleanly w/o phase calculation
                            break

                        if getattr(self.model, 'unwrap_background', None) is not None:
                            # None can happen if set_background returns early bfr calling prepare_filter_and_bg_phase
                            self.model.calculate_phase_map(self._crop(img_data, crop_box))
                            self._process(ll, chw, ax1, ax2, upper, archive=live_mode)
                    except Exception as ex:
                        self.error_stream(f"Error in new image analysis: {ex}")
                        break

                    if live_mode:
                        break   # In Live mode, let the next camera trigger handle new changes (no need to loop)

                    with self._param_lock:
                        if not (self._bg_wrong or self._run_wrong or self._fwhm_wrong):
                            break
            finally:
                self._set_busy(False)
    
    def _fetch_camera_image(self):
        """Reads the latest image and its data from the camera"""
        try:
            img_data = self._camera_proxy.read_attribute(self._attr_name).value
            img_time = self._camera_proxy.read_attribute('ArchivingShotTime').value
            shot_no = self._camera_proxy.read_attribute('ArchivingShotNo').value
            run_no = self._camera_proxy.read_attribute('ArchivingRun').value
            exp_path = self._camera_proxy.read_attribute('ArchivingExperimentPath').value
            if not isinstance(img_data, np.ndarray) or img_data.ndim != 2:
                self.warn_stream(f"Camera image is not a 2D array for shot: {shot_no}")
                return None
        except Exception as ex:
            self.error_stream(f"Error in fetching image : {ex}")
            return None

        # We have to change the internal attributes instead of just using the local variables because
        # methods from Single/MultiFileArchiver (geNewFilePath and Archive) work on those internal attributes.
        self._last_img = img_data
        self._last_shot_info = f"Run: {run_no} | Shot: {shot_no} | Time: {img_time}"
        with self._arch_lock:
            self._archShotNo = shot_no
            self._archRun = run_no
            self._archShotTime = img_time
            if exp_path:
                self._archExpPath = exp_path
            elif not self._archExpPath:
                # Fallback to today's date if camera has no ArchivingExperimentPath set
                self._archExpPath = datetime.now().strftime("%Y%m%d")
                self.warn_stream("Camera has no ArchivingExperimentPath set: Fallback to today's date")
            self._data_folder = rf"Y:\project\agkarsch\Electrons_Cala\{self._archExpPath}\camera\probe-interferometer" + "\\"
        return img_data

    # --- ARCHIVING ---
    def _start_archive_worker(self, z_axis, density_1d, meta_values):
        """Starts a background thread to archive 1D density data and server metadata."""
        if not self._archEnabled:
            self.debug_stream("Archiving currently disabled, skipping save.")
            return
        # Copy arrays so subsequent calcs don't change them mid-write
        z_copy = np.copy(z_axis)
        dens_copy = np.copy(density_1d)
        worker = threading.Thread(
            target=self._save_data_in_thread,
            args=(z_copy, dens_copy, meta_values),
            daemon=True
        )
        worker.start()

    def _save_data_in_thread(self, z_axis, density_1d, meta_values):
        try:
            with self._arch_lock:
                shot_no = self._archShotNo
                fullpath = self._multiArchiver.getNewFilePath()
                self._multiArchiver.makeFileDirectory()
                density_filename = os.path.relpath(
                    path=fullpath,
                    start=self._multiArchiver.getFileDirectory()
                )
                last_write_time = self._multiArchiver.LastWriteTime

                # Start the density .txt file write in parallel (does not need _arch_lock) and save a little bit of time
                file_worker = threading.Thread(
                    target=self._save_density_file,
                    args=(z_axis, density_1d, fullpath, shot_no),
                    daemon=True
                )
                file_worker.start()

                # Write metadata row while still holding _arch_lock so self._arch* cannot change
                self._archiveMetaData(density_filename, meta_values, last_write_time)
        except Exception as ex:
            self.error_stream(f"Error preparing archive paths: {ex}\n{traceback.format_exc()}")

    def _save_density_file(self, z_axis, density_1d, fullpath, shot_no):
        try:
            data_to_save = np.column_stack((z_axis, density_1d))
            np.savetxt(
                fullpath,
                data_to_save,
                header="z [mm]\tPlasma_Density [cm^-3]",
                delimiter="\t",
                fmt="%.6e"
            )
            self.debug_stream(f"Saved density profile to {fullpath}")
            self.RegisterShotEventComplete(shot_no)
        except Exception as ex:
            self.set_state(DevState.FAULT)
            self.set_status(f"Error in density file save: {ex}")
            self.error_stream(f"Error in density file save: {ex}\n{traceback.format_exc()}")

    def _archiveMetaData(self, density_filename, meta_values, last_write_time=None):
        """Appends a row of server attributes + the density txt filename to the metadata file."""
        try:
            self._singleArchiver.Archive(
                meta_values + [density_filename],
                lastWriteTime=last_write_time
            )
        except Exception as ex:
            self.set_state(DevState.FAULT)
            self.set_status(f"Error in metadata save: {ex}")
            self.error_stream(f"Error in metadata save: {ex}\n{traceback.format_exc()}")

    # --- CATCHING EVENTS AND GUI INTERACTIONS ---
    def _process_plots(self):
        """Fast Abel ROI updates (skips phase map FFTs) and only called by GUI Abel interactions"""
        with self._calc_lock:
            self._set_busy(True)
            try:
                with self._param_lock:
                    ll = self._laser_line
                    chw = self._channel_half_width
                    ax1 = self._abel_mask_x1
                    ax2 = self._abel_mask_x2
                    upper = self._upper_channel
                self._process(ll, chw, ax1, ax2, upper, archive=False)
            except Exception as ex:
                self.error_stream(f"Error in abel plots: {ex}\n{traceback.format_exc()}")
            finally:
                self._set_busy(False)

    @DebugIt()
    def image_callback(self, evt):
        if evt.err:
            self.error_stream(f"Camera event error: {evt.err}")
            return
        if not self._live or self._calc_lock.locked():
            return  # Ignore camera shots if in Pause mode or prev img's still calculating

        img_data = self._fetch_camera_image()
        if img_data is None:
            return
        
        self._process_new_image(img_data)
    # PROTECTED REGION END #    //  RealtimeInterferometry.class_variable

    # -----------------
    # Device Properties
    # -----------------

    CameraToSubscribe = device_property(
        dtype='str',
        default_value='ettf/camera/probe-interferometer/Image',
        doc="Which camera (attribute) should this server subscribe to?"
    )

    # ----------
    # Attributes
    # ----------

    # --- OUTPUTS ---
    DataFolder = attribute(dtype='str')
    Busy = attribute(dtype='bool')
    ShotInfo = attribute(dtype='str')
    FinishedRuns = attribute(dtype=('int',), max_dim_x=10000)
    PixelSize = attribute(dtype='float')

    # 2D Outputs
    PhaseMap = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)
    AbelROI_Image = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)

    BackgroundImage = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)
    BackgroundFFT = attribute(dtype=(('float32',),), max_dim_x=4000, max_dim_y=4000)
    BackgroundPeak = attribute(dtype=('int',), max_dim_x=2) # Will store [x, y]

    # 1D Outputs
    Z_Axis = attribute(dtype=('float32',), max_dim_x=4000)
    Phase_1D = attribute(dtype=('float32',), max_dim_x=4000)
    Density_1D = attribute(dtype=('float32',), max_dim_x=4000)
    DensityHistory = attribute(dtype=('str'))

    # --- I/O ---
    CropX = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    CropY = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    CropW = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    CropH = attribute(dtype='int', access=AttrWriteType.READ_WRITE)

    LaserLine = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    ChannelHalfWidth = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    AbelMaskX1 = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    AbelMaskX2 = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    FWHM = attribute(dtype='float', access=AttrWriteType.READ_WRITE)

    Live = attribute(dtype='bool', access=AttrWriteType.READ_WRITE)
    BackgroundRun = attribute(dtype='int', access=AttrWriteType.READ_WRITE)
    UpperChannel = attribute(dtype='bool', access=AttrWriteType.READ_WRITE)

    # ---------------
    # General methods
    # ---------------

    def init_device(self):
        """Initializes the attributes and properties of the RealtimeInterferometry."""
        # PROTECTED REGION ID(RealtimeInterferometry.init_device) ENABLED START #
        ArchivingDevice.init_device(self)
        self.set_change_event("ArchivingLastShotNoSaved", True, False)
        self.set_state(DevState.INIT)
        self.AutoRegisterArchivingLastShotNoSaved = False  # Set explicitly to False and we're calling self.RegisterShotEventComplete
        # ourselves to overcome bug of pushing change_event that archiving is done before files are written.
        self._shotevent_set = False

        # meta-data init
        columns = [
            'State', 
            'BackgroundRun',
            'CropX [mm]', 
            'CropY [mm]', 
            'CropW [mm]', 
            'CropH [mm]',
            'FWHM [px]', 
            'LaserLine [mm]', 
            'ChannelHalfWidth [mm]',
            'AbelMaskX1 [mm]', 
            'AbelMaskX2 [mm]', 
            'UpperChannel',
            'PixelSize [mm/px]', 
            'DensityFileName'
        ]
        self._singleArchiver = SingleFileArchiver(self, columns)
        self._singleArchiver.comment = self.get_name()    # commented header name for .txt
        self._multiArchiver = MultiFileArchiver(self, extension='.txt')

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
        self._busy = False
        self._last_shot_info = "Density Profile (No shot yet)"
        self._upper_channel = True

        # init internal memory for outputs
        self.output_data = {
            'phase_map': np.zeros((10, 10)),
            'abel_img': np.zeros((10, 10)),
            'z_axis': np.zeros(10),
            'phase_1d': np.zeros(10),
            'density_1d': np.zeros(10),
            'bg_img': np.zeros((10, 10)),
            'bg_fft': np.zeros((10, 10)),
            'bg_peak': np.array([0, 0], dtype=int),
            'shot_info': self._last_shot_info
        }
        self._density_history = deque(maxlen=100)   # (shot_info, z, density) of the last 100 shots

        self._param_lock = threading.Lock()
        self._calc_lock = threading.Lock()
        self._arch_lock = threading.Lock()

        # flags for calculations (set to false bc _set_background() calculates them below)
        self._bg_wrong = False
        self._fwhm_wrong = False
        self._run_wrong = False
        self._bg_mean_full = None
        self._last_img = None

        try:
            dev_name, self._attr_name = self.CameraToSubscribe.rsplit("/", 1)
            self._camera_proxy = tango.DeviceProxy(dev_name)
            exp = self._camera_proxy.read_attribute('ArchivingExperimentPath').value
        except Exception as exc:
            self.error_stream(f"Error reading camera attributes: {exc}")
            exp = ''
        if not exp:
            self.warn_stream("No ArchivingExperimentPath in initializing, using today's date for the background folder")
        self._data_folder = rf"Y:\project\agkarsch\Electrons_Cala\{exp or datetime.now().strftime('%Y%m%d')}\camera\probe-interferometer" + "\\"
        # self._data_folder = rf"Y:\project\agkarsch\Electrons_Cala\20261022\camera\probe-interferometer" + "\\"

        self.model = InterferometryModel()
        try: 
            self._set_background(
                self._bg_run,
                True,   # using it for self._run_wrong to also load run images
                (self._crop_x, self._crop_y, self._crop_w, self._crop_h),
                self._fwhm
            )
            self.info_stream("Background images loaded successfully.")
        except Exception as e:
            self.error_stream(f"Failed to load background images: {e}")

        for name in ("PhaseMap", "AbelROI_Image", "Phase_1D", "Density_1D", "Z_Axis", "BackgroundFFT", "Busy", "ShotInfo"):
            self.set_data_ready_event(name, True)

        try:
            self._event_id = self._camera_proxy.subscribe_event(
                self._attr_name,
                tango.EventType.DATA_READY_EVENT,
                self.image_callback,
                stateless=True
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
            try:    # delete_device is run w/ Init cmd on Jive, which runs init_device. So, if not unsubscribed,
                self._camera_proxy.unsubscribe_event(self._event_id)    # we would have two active subscriptions when Init on Jive.
            except Exception:
                self.error_stream(f"Error in unsubscribing from event: {self._event_id} --perhaps camera server is offline?")
                pass    # to ensure delete_device doesn't crash if camera server is offline when closing this server
            self._event_id = None
        # PROTECTED REGION END #    //  RealtimeInterferometry.delete_device

    # --------
    # Commands
    # --------
    @command
    def ReprocessNewImage(self):
        """Re-run analysis on the last camera image"""
        # Added if clause below to solve 'queuing' bug: if roi is dragged 5 times during a calculation,
        # 5 threads are spawned below that do the calculation again 5 times even though the required 
        # value was on the last drag. Suplement the 'no-extra spawning' with a while loop in process_new_image()
        if self._calc_lock.locked():
            return
        threading.Thread(target=self._process_new_image, args=(self._last_img,), daemon=True).start()

    @command
    def ReprocessPlots(self):
        """Re-run only the Abel/plot step on the last phase map (Abel box changes)."""
        # A similar while True logic and skipping multi-threading on _process_plots like above in
        # reprocess_new_image isn't needed bc _process_plots is already fast 
        if self._last_img is not None:
            threading.Thread(target=self._process_plots, daemon=True).start()

    @command
    def RefreshLastImage(self):
        """Pulls the latest image from the camera proxy on demand and runs analysis (used in Pause mode)."""
        if self._calc_lock.locked():
            return
        img_data = self._fetch_camera_image()
        if img_data is not None:
            threading.Thread(target=self._process_new_image, args=(img_data,), daemon=True).start()
    
    @DebugIt()
    def ShotEvent(self):
        """Called automatically by ArchivingDevice.Archive() when the ExperimentControlServer fires a shot."""
        self._shotevent_set = True
        self.debug_stream("ShotEvent received: archiving the next incoming image..")

    # ------------------
    # Attributes methods
    # ------------------

    # --- READ METHODS ---
    def read_DataFolder(self):
        return self._data_folder

    def read_Live(self):
        return self._live

    def read_Busy(self):
        return self._busy

    def read_ShotInfo(self): 
        return self.output_data['shot_info']

    def read_PixelSize(self):
        return self.model.s_pix * 1e3  # 0.010471 mm/px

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

    def read_DensityHistory(self):
        # dict changed to str to be able to be carried through tango
        return json.dumps([
            {'shot_info': s, 'z': z.tolist(), 'density': d.tolist()}
            for s, z, d in list(self._density_history)
        ])  # list() snapshots the deque so a shot arriving mid-read can't change it

    def read_BackgroundImage(self):
        return self.output_data['bg_img']

    def read_BackgroundFFT(self):
        return self.output_data['bg_fft']

    def read_BackgroundPeak(self):
        return self.output_data['bg_peak']

    def read_FinishedRuns(self):
        runs = hp.get_finished_runs(self._data_folder)
        return np.array(runs, dtype=int)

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

    def read_UpperChannel(self):
        return self._upper_channel

    # --- WRITE METHODS ---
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

    def write_UpperChannel(self, value):
        with self._param_lock:
            self._upper_channel = bool(value)

    # Overwriting inherited archiving writing methods to sync directly from camera instead of ArchivingServer
    def write_ArchivingShotNo(self, value):
        pass  

    def write_ArchivingRun(self, value):
        pass 

    def write_ArchivingShotTime(self, value):
        pass


def main(args=None, **kwargs):
    """Main function of the RealtimeInterferometry module."""
    # PROTECTED REGION ID(RealtimeInterferometry.main) ENABLED START #
    return run((RealtimeInterferometry,), args=args, **kwargs)
    # PROTECTED REGION END #    //  RealtimeInterferometry.main


if __name__ == '__main__':
    main()