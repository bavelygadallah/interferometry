import numpy as np
import helpers as hp
from skimage.restoration import unwrap_phase
from skimage.feature import peak_local_max

class InterferometryModel:
    def __init__(self):
        # --- FIXED PARAMETERS ---
        self.s_pix = 10.471e-6
        self.wavel = 800e-9
        self.supergaussian_order = 5
        self.laser_from_right = True
        self.upper = True

        # Internal memory
        self.background = None
        self.nx = 0
        self.ny = 0
        self.peaks_backg = None
        self.rr0 = None

    def prepare_background(self, background_image):
        """Called ONCE during initialization to set the baseline."""
        self.background = background_image
        self.nx = len(self.background[0])
        self.ny = len(self.background)

        FFT_backg = hp.FFT(self.background)
        backg_fft = np.log(np.abs(FFT_backg)**2)

        self.peaks_backg = peak_local_max(backg_fft[:, :int(self.nx/2)], min_distance=20, num_peaks=1)

        nxx, nyy = np.meshgrid(np.linspace(-self.nx/2, self.nx/2, self.nx), 
                               np.linspace(-self.ny/2, self.ny/2, self.ny))
        self.rr0 = np.sqrt((nxx)**2 + (nyy)**2)

        return backg_fft, self.peaks_backg

    def run_analysis(self, data, laser_line, channel_half_width, abel_mask_x1, abel_mask_x2, FWHM_gaussian):
        """Called every time a new shot arrives or the user drags a UI shape."""
        if self.background is None:
            return None

        # --- Dynamic Filter ---
        gaussian_filter = hp.gaussian_1d_FWHM(0, FWHM_gaussian, self.rr0, n=self.supergaussian_order)
        gaussian_filter_backg = np.roll(gaussian_filter, int(self.peaks_backg[0,0] - self.ny/2), 0)
        gaussian_filter_backg = np.roll(gaussian_filter_backg, int(self.peaks_backg[0,1] - self.nx/2), 1)

        # --- Background Phase ---
        FFT_backg = hp.FFT(self.background)
        filtered_background = FFT_backg * gaussian_filter_backg
        phase_backg = hp.Phase(filtered_background)
        unwrap_background = unwrap_phase(phase_backg)

        # --- Data Phase ---
        FFT_data = hp.FFT(data)
        image_fft = np.log(np.abs(FFT_data)**2)

        filtered_FFT = FFT_data * gaussian_filter_backg
        phase_data = hp.Phase(filtered_FFT)
        unwrap_data = unwrap_phase(phase_data)

        # --- Subtraction & Tilt Correction ---
        subtraction_data = unwrap_data - unwrap_background
        masked_subtraction_data = subtraction_data[laser_line-channel_half_width:laser_line+channel_half_width, abel_mask_x1:abel_mask_x2]

        nx_ch = masked_subtraction_data.shape[1]
        x_ax  = np.arange(nx_ch)
        untilted_subtraction_data = hp.rotate(subtraction_data, hp.tilt_angle(masked_subtraction_data, x_ax, self.upper)) 

        masked_untilted_subtraction_data = untilted_subtraction_data[laser_line-channel_half_width:laser_line+channel_half_width, abel_mask_x1:abel_mask_x2]

        # --- Abel Inversion & Density ---
        symmetric_image_data = hp.Symmetrizing(masked_subtraction_data, channel_half_width)
        zero_background_data = hp.ZeroBackground(symmetric_image_data, channel_half_width)

        if self.laser_from_right:
            zero_background_data = np.flip(zero_background_data, 1)

        abel_final_data = hp.Abel(zero_background_data)
        n_e_data = hp.plasmadens(self.wavel, self.s_pix, abel_final_data) * 1e-6 

        z = np.linspace(0, len(zero_background_data[0,:])-1, len(zero_background_data[0,:])) * self.s_pix * 1e3

        return {
            'image_fft': image_fft,
            'untilted_subtraction_data': untilted_subtraction_data,
            'masked_untilted_subtraction_data': masked_untilted_subtraction_data,
            'z': z,
            'phase_1d': zero_background_data[channel_half_width, :],
            'density_1d': n_e_data[channel_half_width, :]
        }