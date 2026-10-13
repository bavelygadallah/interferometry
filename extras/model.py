import matplotlib.pyplot as plt
import signal
from pathlib import Path
import numpy as np
import os
import matplotlib
matplotlib.use('TkAgg')  # Use a different backend such as TkAgg
from matplotlib.colors import LogNorm
import time
import helpers as hp
from skimage.restoration import unwrap_phase
import imageio
from skimage.feature import peak_local_max
import sys


folder = 'Z:/Ayache/fringe_analysis/realtime_interferometry/for_Bavely/data/'
#basepath = 'Z:/Electrons_Cala/'
#folder=basepath+date+'/camera/probe-interferometer/'

# ----- USER INTERACTION -----------

# !!! parameters that have to be set !!!
date = 20261001   #
#date = int(input("Enter Today's date in the format YYMMDD: "))
FWHM_gaussian = 15  #FWHM of super-gaussian Fourier filter
supergaussian_order = 5 # order of super-gaussian filter
abel_mask_x1 = 10 # ROI in x-dimension left
abel_mask_x2 = 1810 # ROI in x-dimension right
laser_line =  340 # plasma channel position
channel_half_width =120 # ROI size in y-dimension, half the width of one of the channels 
# is the laser coming from the right in the image?
laser_from_right = True
# upper copy of the channel?
upper = True
# choose the run number of your background shots (without plasma)
background_run = 3 #int(input("Enter run number for probe background: "))
# camera
s_pix = 10.471e-6 # in meter #measure for example by movement of hexapod and measuring shadow movement of gas cell or nozzle
# Laser central wavelength
wavel = 800e-9 # in meter

# --------------------------

# Loading background images and averaging
backgroundimages=hp.loadImages_run(folder,background_run)
background=hp.MeanImage(backgroundimages)

"""
plt.figure(1)
plt.imshow(background, vmin=np.min(background), vmax=4.5e+3)
plt.colorbar()
plt.show()"""

#for manipulating images based on pixel dimensions
nx = len(background[0])
ny = len(background)

#FFT on background images to determine carrier fringe frequency
FFT_backg = hp.FFT(background)
backg_fft = np.log(np.abs(FFT_backg)**2)

# find peaks sorted by intensity (change num_peaks to change the number of peaks included) (performing the search on half the image if faster )
peaks_backg = peak_local_max(backg_fft[:,:int(nx/2)], min_distance=20,num_peaks=1)
"""
plt.figure(2)
plt.imshow(backg_fft, vmin=np.min(backg_fft), vmax=np.max(backg_fft))
for i in range(0,len(peaks_backg)):
    plt.plot(peaks_backg[i,1],peaks_backg[i,0],'kx')
plt.colorbar()
plt.show()"""

# Setting up gaussian filter in Fourier space 
# distance to center                    
nxx, nyy = np.meshgrid(np.linspace(-nx/2,nx/2,nx),np.linspace(-ny/2,ny/2,ny))
rr0 = np.sqrt((nxx)**2+(nyy)**2)
gaussian_filter = hp.gaussian_1d_FWHM(0 ,FWHM_gaussian,rr0,n=supergaussian_order)
#shift gaussian filter to frequency peak first in y direction, then x
gaussian_filter_backg = np.roll(gaussian_filter, int(peaks_backg[0,0] - ny/2), 0)
gaussian_filter_backg = np.roll(gaussian_filter_backg, int(peaks_backg[0,1] - nx/2), 1)

filtered_background = FFT_backg * gaussian_filter_backg
""""
plt.figure(3)
plt.imshow(filtered_background)
"""

# phase background
phase_backg = hp.Phase(filtered_background)   #This is where the problem is. The only different function here is peaks and peaks_backg
"""
plt.figure(4)
plt.imshow(phase_backg)
"""

# unwrapping background
unwrap_background = unwrap_phase(phase_backg)

# ------- USER INTERACTION --------
run = True
def signal_handler(signal, frame):      #Where is the background image acquisition ?
    global run
    print("\n Exiting")
    run = False
# -------------------------    

signal.signal(signal.SIGTERM, signal_handler)
file_ext = '*.png'
oldFile = []

t1 = time.time()
first_iteration = True  # Flag to track the first iteration

# ----- USER INTERACTION -------

while run:
#     print(time.time()-t1)
    t1 = time.time()
    try:
        fileList, data = hp.loadcurrImage(folder)
  
    except Exception as e:
      print("An error occurred:", str(e))
      time.sleep(4)
      continue
    newestfile = folder + fileList[-1]
    if oldFile != newestfile:            
        try:
            while first_iteration:
            # ------------------------------
                oldFile = newestfile
                timeModified = time.ctime(os.path.getmtime(newestfile))
                print("New file, last modified: {}".format(timeModified), end="\r")
                    
                FFT_data =hp.FFT(data)
                image_fft = np.log(np.abs(FFT_data)**2)
    
                filtered_FFT = FFT_data  * gaussian_filter_backg
                # phase
                phase_data =hp.Phase(filtered_FFT)
                # unwrapping  
                unwrap_data = unwrap_phase(phase_data)
                #plt.imshow(unwrap_data)
                
                # background subtraction  
                subtraction_data = unwrap_data - unwrap_background
                
                # masking ROI of plasma channel to be used for tilt detection
                masked_subtraction_data = subtraction_data[laser_line-channel_half_width:laser_line+channel_half_width,abel_mask_x1:abel_mask_x2]
    
                # tilt correction calculation
                nx_ch = masked_subtraction_data.shape[1]
                x_ax  = np.arange(nx_ch)
                untilted_subtraction_data = hp.rotate(subtraction_data,hp.tilt_angle(masked_subtraction_data,x_ax,upper)) 
    
                # masking tilt corrected phase map for ROI for Abel inversion
                masked_untilted_subtraction_data = untilted_subtraction_data[laser_line-channel_half_width:laser_line+channel_half_width,abel_mask_x1:abel_mask_x2]
    
                FS = 20

                # ---------- PLOTTING -------------

                fig, axes = plt.subplots(2, 3, figsize=(16, 8))
                (ax_bg, ax_fft, ax1), (ax2, ax3, ax4) = axes

                # --- Background ---
                im_bg = ax_bg.imshow(background, vmin=np.min(background), vmax=4.5e3)
                fig.colorbar(im_bg, ax=ax_bg)
                ax_bg.set_title('Background')

                # --- Background FFT with peaks ---
                im_fft = ax_fft.imshow(backg_fft, vmin=np.min(backg_fft), vmax=np.max(backg_fft))
                ax_fft.plot(peaks_backg[:, 1], peaks_backg[:, 0], 'kx', linestyle='none')
                ax_fft.autoscale(False)  # keep the peak markers from changing the image extent
                fig.colorbar(im_fft, ax=ax_fft)
                ax_fft.set_title('Background FFT')

                # --- background subtracted untilted phase map with laser line ---
                im1 = ax1.imshow(untilted_subtraction_data, vmin=np.nanmin(untilted_subtraction_data), vmax=np.nanmax(untilted_subtraction_data),cmap='seismic')
                ax1.axhline(laser_line, color='lime', lw=1.0, label=f'Laser line = {laser_line}')
                ax1.legend()
                ax1.set_title('Tilt-corrected phase map')
                fig.colorbar(im1, ax=ax1)

                #Masked phase map for Abel inversion
                im2 = ax2.imshow(masked_untilted_subtraction_data, vmin=np.nanmin(masked_untilted_subtraction_data), vmax=np.nanmax(masked_untilted_subtraction_data),cmap='seismic')
                ax2.axhline(channel_half_width, color='lime', lw=1.0, label=f'Laser line')
                ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.45))
                ax2.set_title('ROI for Abel inversion')
                fig.colorbar(im2, ax=ax2)

                # --- Processing ---
                symmetric_image_data = hp.Symmetrizing(masked_subtraction_data, channel_half_width)
                zero_background_data = hp.ZeroBackground(symmetric_image_data, channel_half_width)
                if laser_from_right:
                    zero_background_data = np.flip(zero_background_data, 1)

                z = np.arange(zero_background_data.shape[1]) * s_pix * 1e3  # mm

                ax3.plot(z, zero_background_data[channel_half_width, :], linewidth=4.0)
                if laser_from_right:
                    ax3.xaxis.set_inverted(True)  # inverted axis to match laser 
                ax3.set_xlabel('z [mm]', fontsize=FS*0.85)
                ax3.set_ylabel('Center line Phase', fontsize=FS*0.85)

                abel_final_data = hp.Abel(zero_background_data)

                #centerline density
                n_e_data = hp.plasmadens(wavel, s_pix, abel_final_data) * 1e-6  # m^-3 -> cm^-3

                ax4.plot(z, n_e_data[channel_half_width, :], linewidth=4.0)
                if laser_from_right:
                    ax4.xaxis.set_inverted(True)  # inverted axis to match laser 
                ax4.set_xlabel('z [mm]', fontsize=FS*0.85)
                ax4.set_ylabel(r'Density [cm$^{-3}$]', fontsize=FS*0.85)
                ax4.set_ylim(0, 2.5e18)
                plt.yticks(fontsize=FS*0.85)
                
                fig.tight_layout()
                plt.show(block=False)
                plt.pause(0.1)
            
            # ----------------

            # ----- USER INTERACTION ------

            # Prompt the user for parameter confirmation
                user_input = input('Are the parameters correct? (yes/no): ')

            # Check user's input
                if user_input.lower() == 'yes':
                    print('Parameters are set')
                    plt.close('all') # Close the plot
                    break
                else:
                    laser_line = int(input("Enter new vertical position of Laser: "))
                    channel_half_width = int(input("Enter new channel half-width: "))
                    FWHM_gaussian = int(input("Enter new super-gaussian FWHM: "))

                    #define new filter and redo background phase
                    gaussian_filter = hp.gaussian_1d_FWHM(0 ,FWHM_gaussian,rr0,n=supergaussian_order)
                    #shift gaussian filter to frequency peak first in y direction, then x
                    gaussian_filter_backg = np.roll(gaussian_filter, int(peaks_backg[0,0] - ny/2), 0)
                    gaussian_filter_backg = np.roll(gaussian_filter_backg, int(peaks_backg[0,1] - nx/2), 1)

                    filtered_background = FFT_backg * gaussian_filter_backg
                    # phase background
                    phase_backg = hp.Phase(filtered_background) 
                    # unwrapping background
                    unwrap_background = unwrap_phase(phase_backg)

                # --------------------------
            
            first_iteration = False  # Update the flag after the first iteration

            # After first iteration is done these portions of the code run for every shot

            oldFile = newestfile
            timeModified = time.ctime(os.path.getmtime(newestfile))
            print("New file, last modified: {}".format(timeModified), end="\r")
                
            FFT_data =hp.FFT(data)
            image_fft = np.log(np.abs(FFT_data)**2)
            filtered_FFT = FFT_data  * gaussian_filter_backg

            # phase
            phase_data =hp.Phase(filtered_FFT)

            # unwrapping  
            unwrap_data = unwrap_phase(phase_data)
            #plt.imshow(unwrap_data)
            
            # background subtraction  
            subtraction_data = unwrap_data - unwrap_background
            
            #masking ROI of plasma channel to be used for tilt detection
            masked_subtraction_data = subtraction_data[laser_line-channel_half_width:laser_line+channel_half_width,abel_mask_x1:abel_mask_x2]

            #tilt correction calculation
            nx_ch = masked_subtraction_data.shape[1]
            x_ax  = np.arange(nx_ch)
            untilted_subtraction_data = hp.rotate(subtraction_data,hp.tilt_angle(masked_subtraction_data,x_ax,upper)) 

            #masking tilt corrected phase map for ROI for Abel inversion
            masked_untilted_subtraction_data = untilted_subtraction_data[laser_line-channel_half_width:laser_line+channel_half_width,abel_mask_x1:abel_mask_x2]
            abel_dim_x = abel_mask_x2 - abel_mask_x1
            abel_dim_y = 2*channel_half_width
            """
            plt.plot(1)
            plt.imshow(masked_subtraction_data)
            plt.draw()
            plt.pause(10)
            """
            
            if ax1 is None or ax2 is None:
               plt.figure(figsize=(12, 6))  # Create a new figure
               ax1 = plt.subplot(1, 2, 1)  # Left subplot
               ax2 = plt.subplot(1, 2, 2)  # Right subplot
            else:
              ax1.clear()  # Clear the left subplot
              ax2.clear()  # Clear the right subplot
            
            # symmetrizing channel
            symmetric_image_data = hp.Symmetrizing(masked_subtraction_data,  channel_half_width)
            
            # setting backgound to 0
            zero_background_data = hp.ZeroBackground(symmetric_image_data,  channel_half_width)
            
            # laser direction
            if laser_from_right:
                                zero_background_data = np.flip(zero_background_data, 1)

            z = np.linspace(0,len(zero_background_data[0,:])-1,len(zero_background_data[0,:]))*s_pix*1e3
            FS = 30
            plt.subplot(1, 2, 1)
            ax1.clear()
            ax1.plot(np.linspace(0,len(zero_background_data[0,:])-1,len(zero_background_data[0,:]))*s_pix*1e3, zero_background_data[ channel_half_width,:],linewidth=4.0)
            ax1.set_xlabel('z [mm]')
            ax1.set_ylabel(r'Phase Difference', fontsize=FS)
            plt.yticks(fontsize=FS)
            plt.show(block=False)
            plt.tight_layout()
            plt.pause(1)
            #save Data
            """
            np.save("20210325_run26_2ndjet_phase_mean.npy", mean, allow_pickle=False)
            np.save("20210325_run26_2ndjet_phase_standarddeviation.npy", std, allow_pickle=False)
            np.save("20210325_run26_2ndjet_zaxis[mm].npy", z, allow_pickle=False)
            """
            
            # Abel inversion
            abel_final_data = hp.Abel(zero_background_data)
            
            # Centerline density
            n_e_data = hp.plasmadens(wavel, s_pix, abel_final_data) * 1e-6  # cm^-3

            plt.subplot(1, 2, 2)
            ax2.clear()
            ax2.plot(np.linspace(0, len(zero_background_data[0, :]) - 1, len(zero_background_data[0, :])) * s_pix * 1e3, n_e_data[channel_half_width, :],linewidth=4.0)
            ax2.set_xlabel('z [mm]')
            ax2.set_ylim(-0.8,2.0e+18)
            ax2.set_ylabel(r'Density [$cm^{-3}$]', fontsize=FS)
            plt.yticks(fontsize=FS)
            plt.show(block=False)
            plt.tight_layout()
            plt.pause(1)       

        except Exception as e:
            print("An error occurred:", str(e))
            time.sleep(4)
      
    else:
            print('no new file since:',timeModified, end="\r")         
            time.sleep(2)
            run = True
            print("Processing file:", newestfile)