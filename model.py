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
        self.subtraction_data = None

    @staticmethod
    def compute_background_fft(cropped_background_image):
        """Doesn't set bg variables but returns the backg_fft and its peaks"""
        nx = cropped_background_image.shape[1]
        FFT_backg = hp.FFT(cropped_background_image)
        backg_fft = np.log(np.abs(FFT_backg)**2 + 1e-12)
        peaks_backg = peak_local_max(backg_fft[:, :int(nx / 2)], min_distance=20, num_peaks=1)
        return backg_fft, peaks_backg

    def set_background(self, cropped_background_image):
        """Sets bg variables after FFT (i.e. self.peaks_backg, self.rr0, self.FFT_backg) w/o returning to use in later calc"""
        self.background = cropped_background_image
        self.ny, self.nx = self.background.shape

        self.FFT_backg = hp.FFT(self.background)
        backg_fft = np.log(np.abs(self.FFT_backg)**2 + 1e-12)
        self.peaks_backg = peak_local_max(backg_fft[:, :int(self.nx / 2)], min_distance=20, num_peaks=1)

        nxx, nyy = np.meshgrid(
            np.linspace(-self.nx / 2, self.nx / 2, self.nx),
            np.linspace(-self.ny / 2, self.ny / 2, self.ny)
        )
        self.rr0 = np.sqrt(nxx**2 + nyy**2)

    def prepare_filter_and_bg_phase(self, FWHM_gaussian):
        """Run only on startup or when Crop or FWHM"""
        gaussian_filter = hp.gaussian_1d_FWHM(0, FWHM_gaussian, self.rr0, n=self.supergaussian_order)
        self.gaussian_filter_backg = np.roll(gaussian_filter, int(self.peaks_backg[0, 0] - self.ny / 2), 0)
        self.gaussian_filter_backg = np.roll(self.gaussian_filter_backg, int(self.peaks_backg[0, 1] - self.nx / 2), 1)

        filtered_background = self.FFT_backg * self.gaussian_filter_backg
        phase_backg = hp.Phase(filtered_background)
        self.unwrap_background = unwrap_phase(phase_backg)

    def calculate_phase_map(self, cropped_data):
        """Runs on cam shots"""
        FFT_data = hp.FFT(cropped_data)
        filtered_FFT = FFT_data * self.gaussian_filter_backg
        phase_data = hp.Phase(filtered_FFT)
        unwrap_data = unwrap_phase(phase_data)

        self.subtraction_data = unwrap_data - self.unwrap_background
    
    def calculate_plots(self, laser_line, channel_half_width, abel_mask_x1, abel_mask_x2):
        # Calculate Abel box coordinates
        y_start = max(0, laser_line - channel_half_width)
        y_end = min(self.subtraction_data.shape[0], laser_line + channel_half_width)
        x_start = max(0, abel_mask_x1)
        x_end = min(self.subtraction_data.shape[1], abel_mask_x2)

        masked_subtraction_data = self.subtraction_data[y_start:y_end, x_start:x_end]

        # Prevent 0 size crash of Abel box
        if masked_subtraction_data.size == 0:
            return None

        nx_ch = masked_subtraction_data.shape[1]
        x_ax  = np.arange(nx_ch)
        
        # Tilt correction calculation
        untilted_subtraction_data = hp.rotate(self.subtraction_data, hp.tilt_angle(masked_subtraction_data, x_ax, self.upper)) 

        # Masking tilt corrected phase map
        masked_untilted_subtraction_data = untilted_subtraction_data[y_start:y_end, x_start:x_end]

        # --- Processing ---
        symmetric_image_data = hp.Symmetrizing(masked_untilted_subtraction_data, channel_half_width)
        # TODO: Original script had masked_subtraction_data instead: typo?
        zero_background_data = hp.ZeroBackground(symmetric_image_data, channel_half_width)

        if self.laser_from_right:
            zero_background_data = np.flip(zero_background_data, 1)

        abel_final_data = hp.Abel(zero_background_data)
        n_e_data = hp.plasmadens(self.wavel, self.s_pix, abel_final_data) * 1e-6 

        z = np.linspace(0, len(zero_background_data[0,:])-1, len(zero_background_data[0,:])) * self.s_pix * 1e3

        return {
            'untilted_subtraction_data': untilted_subtraction_data,
            'masked_untilted_subtraction_data': masked_untilted_subtraction_data,
            'z': z,
            'phase_1d': zero_background_data[channel_half_width, :],
            'density_1d': n_e_data[channel_half_width, :]
        }
        

    # def run_analysis(self, cropped_data, laser_line, channel_half_width, abel_mask_x1, abel_mask_x2, FWHM_gaussian):
    #     """Processes the pre-cropped data using the parameters from the GUI."""
    #     if self.background is None:
    #         return None

    #     # --- Dynamic Filter ---
    #     gaussian_filter = hp.gaussian_1d_FWHM(0, FWHM_gaussian, self.rr0, n=self.supergaussian_order)
    #     gaussian_filter_backg = np.roll(gaussian_filter, int(self.peaks_backg[0,0] - self.ny/2), 0)
    #     gaussian_filter_backg = np.roll(gaussian_filter_backg, int(self.peaks_backg[0,1] - self.nx/2), 1)

    #     # --- Background Phase ---
    #     FFT_backg = hp.FFT(self.background)
    #     filtered_background = FFT_backg * gaussian_filter_backg
    #     phase_backg = hp.Phase(filtered_background)
    #     unwrap_background = unwrap_phase(phase_backg)

    #     # --- Data Phase ---
    #     FFT_data = hp.FFT(cropped_data)
    #     image_fft = np.log(np.abs(FFT_data)**2 + 1e-12)

    #     filtered_FFT = FFT_data * gaussian_filter_backg
    #     phase_data = hp.Phase(filtered_FFT)
    #     unwrap_data = unwrap_phase(phase_data)

    #     # --- Subtraction & Tilt Correction ---
    #     subtraction_data = unwrap_data - unwrap_background
        
    #     # Apply the Abel Masks and Channel Width
    #     y_start = max(0, laser_line - channel_half_width)
    #     y_end = min(subtraction_data.shape[0], laser_line + channel_half_width)
    #     x_start = max(0, abel_mask_x1)
    #     x_end = min(subtraction_data.shape[1], abel_mask_x2)
        
    #     masked_subtraction_data = subtraction_data[y_start:y_end, x_start:x_end]

    #     nx_ch = masked_subtraction_data.shape[1]
    #     x_ax  = np.arange(nx_ch)
    #     untilted_subtraction_data = hp.rotate(subtraction_data, hp.tilt_angle(masked_subtraction_data, x_ax, self.upper)) 
    #     untilted_subtraction_data = np.nan_to_num(untilted_subtraction_data, nan=0.0)

    #     # Apply the same mask to the untilted data for the final ROI display
    #     masked_untilted_subtraction_data = untilted_subtraction_data[y_start:y_end, x_start:x_end]

    #     # --- Abel Inversion & Density ---
    #     symmetric_image_data = hp.Symmetrizing(masked_subtraction_data, channel_half_width)
    #     zero_background_data = hp.ZeroBackground(symmetric_image_data, channel_half_width)

    #     if self.laser_from_right:
    #         zero_background_data = np.flip(zero_background_data, 1)

    #     abel_final_data = hp.Abel(zero_background_data)
    #     n_e_data = hp.plasmadens(self.wavel, self.s_pix, abel_final_data) * 1e-6 

    #     z = np.linspace(0, len(zero_background_data[0,:])-1, len(zero_background_data[0,:])) * self.s_pix * 1e3

    #     return {
    #         'image_fft': image_fft,
    #         'untilted_subtraction_data': untilted_subtraction_data,
    #         'masked_untilted_subtraction_data': masked_untilted_subtraction_data,
    #         'z': z,
    #         'phase_1d': zero_background_data[channel_half_width, :],
    #         'density_1d': n_e_data[channel_half_width, :]
    #     }