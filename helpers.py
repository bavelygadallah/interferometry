import numpy as np
import os
import imageio
from pathlib import Path
import scipy.constants as const
import abel
from skimage.transform import warp, ProjectiveTransform


def loadcurrImage(folder):
    '''
    Loads the last file that was written within the folder, so the most upto date.

            Parameters:
                    folder (string): The folderpath where the image is.
            Returns:
                    Image (numpy array): A n x v_res x h_res array with n images loaded from the folderpath
                    with h_res and v_res resolution.
    '''
    fileList = []
    for num,path in enumerate(Path(folder).rglob('*.png')):
        fileList.append(path.name)
    fileList = sorted(fileList)
    curr_image = imageio.imread(folder+fileList[-1])
    curr_image = np.asarray(curr_image,dtype=np.float32)
    return fileList, curr_image

def get_finished_runs(folder):
    runs = set()
    latest_filename = ""
    latest_run = None
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.name
                if name.endswith('.png') and '__' in entry.name:
                    # Filename format: Date_Time_Shot_Run__CameraName.png
                    prefix = name.split('__', 1)[0]
                    parts = prefix.split('_')
                    if len(parts) >= 4 and parts[3].isdigit():
                        run_num = int(parts[3])
                        runs.add(run_num)
                        # Because filenames start with YYYYMMDD_HHMMSSmmm,
                        # string comparison directly gives the newest file!
                        if name > latest_filename:
                            latest_filename = name
                            latest_run = run_num
    except OSError as e:
        print(f"Error scanning folder {folder}: {e}")
        return []
    # I used date comparison instead of just removing 'highest' run number because i'm not sure if 
    # someone can set a high run number then continue with smaller one.
    if latest_run is not None:
        runs.discard(latest_run)
        
    return sorted(runs)
    

def loadImages_run(folder, run, max_images=5):
    '''
        Loads all images in a given folder into numpy arrays.
    
                Parameters:
                        folder (string): The folderpath where eSpec images lie
                Returns:
                        Images (numpy array): A n x v_res x h_res array with n images loaded from the folderpath
                        with h_res and v_res resolution.
        '''
    
    images = []
    searchstr = f'*_*_*_{str(run)}__*.png'

    file_paths = sorted(Path(folder).glob(searchstr))[-max_images:]

    for path in file_paths:
        img = imageio.imread(path)
        if img is not None:
            images.append(img)

    return np.asarray(images)


def MeanImage(images):
    '''
    Returns mean of a N number of Images. 
            Parameters:
                    image (numpy array): A n x v_res x h_res where n is the number of images
            Returns:
                    mean_image (numpy array): A v_res x h_res array which is the mean image.
    '''
    if len(images.shape)==3: # check if there is exactly one background image or multiple that are averaged
        mean_image = np.mean(images,0)
    elif len(images.shape)>3:
        print('something wrong with background image')
    return mean_image
#%% 
# -------
# Basic functions and parameters
# -------



def lambda_p(n_e):
    return(2*np.pi*const.c*np.sqrt(const.m_e*const.epsilon_0/(const.e**2*n_e)))

def k_p(n_e):
    return(1./(const.c*np.sqrt(const.m_e*const.epsilon_0/(const.e**2*n_e))))

def omega_p(n_e):
    return(2*np.pi*const.c/ lambda_p(n_e))
        
def n_elec(lambda_p):
    return((2*np.pi*const.c/lambda_p)**2*(const.m_e*const.epsilon_0/(const.e**2)))

def n_crit(lambda_0):
    return(n_elec(lambda_0))

r_e = const.e**2/(4*np.pi*const.epsilon_0*const.m_e*const.c**2)

def P_c(n_e):
    return(2*const.m_e*const.c**3*n_crit/(r_e*n_e))

def matched_a0(P,n_e):
    return(2*(P/P_c(n_e))**(1./3))

def matched_waist(P,n_e):
    return(2*np.sqrt(matched_a0(P,n_e))/k_p(n_e))

def v_g(n_e, lambda_0=0.8e-6):
    n_c = n_crit(lambda_0)
    return(const.c*np.sqrt(1-n_e/n_c))

def calc_a0(P,w0,lambda_0):
    I0 = 2*P/(np.pi*w0**2)
    E0 = np.sqrt(2*I0/(const.epsilon_0*const.c))
    a0 = E0*(lambda_0/(2*np.pi))/(const.m_e*const.c**2/const.e)
    return(I0, a0)
#%%

def gaussian_1d_FWHM(x_0,Δx,x, n = 1):
        '''
        Returns a n-th order (super-)gaussian based on a given full-width at half maximum (FWHM).

        Parameters
        ----------
        x_0 : float
            center of the distribution.
        Δx : float
            full-width at half maximum (FWHM).
        x : 1D numpy.array
            axis along which the gaussian is initiated.
        n : TYPE, optional
            Order of the supergaussian function. The default is 1 (normal distribution).

        Returns
        -------
        numpy.array with function values.

        '''
        #  using a central wavelength 
        xi = Δx/(2*np.log(2)**(1./(2*n)))
        return(np.exp(-(((x_0-x)/xi)**2)**n))
    
def FFT(data):
    '''
    Calculates the 2D discrete Fourier transform and shifts the zero-frequency component to the center of the spectrum.

        Parameters
        ----------
        data : 2D numpy.array that is to be fourier transformed

        Returns
        -------
        complex ndarray

    '''
    FFT = np.fft.fft2(data)
    FFT_shift = np.fft.fftshift(FFT)
    
    return FFT_shift
    
def Mod2pi(data):
    '''
    Calculates the modulus 2pi phase of the interference pattern.
    
        Parameters
        ----------
        data : complex 2D numpy.array

        Returns
        -------
        2D numpy.array
    '''
    IM = data.imag
    RE = data.real
    phase = np.arctan2(IM,RE)
    
    return phase

def Phase(data):
    '''
    Inverses the shifting of the zero-frequency component from the center of the spectrum, calculates the 2D inverse discrete Fourier transform and calculates the modulus 2pi phase of the interference pattern.
       
        Parameters
        ----------
        data : complex 2D numpy.array

        Returns
        -------
        2D numpy.array
    '''
    masked_FFT = np.fft.ifftshift(data)
    IFFT = np.fft.ifft2(masked_FFT)
    phase = Mod2pi(IFFT)
    
    return phase
    
def Symmetrizing(data, center):
    '''
    Symmetrize the channel by taking the mean between each half of the channel.
    
    Parameters
        ----------
        data : 2D numpy.array
        
        center: int
            position value in y dimension, where the center of the channel is

        Returns
        -------
        2D numpy.array
    '''
    half_1 = data[:center, :]
    half_2 = np.flip(data[center:, :],axis=0)
    mean = (half_1 + half_2)/2
    symmetric = np.append(mean, np.flip(mean,axis=0), axis=0)
    
    return symmetric

def ZeroBackground(data, center):
    '''
    Set the edge of the channel distribution to zero and shift rest of data accordingly.
    
    Parameters
        ----------
        data : 2D numpy.array
        
        center: int
            position value in y dimension, where the center of the channel is

        Returns
        -------
        2D numpy.array
    '''
    for i in range(len(data[0,:])):
        if data[center,100] > data[0,100]:
            minimum = np.min(data[:,i])
            data[:,i] = data[:,i] - minimum
        else:
            maximum = np.max(data[:,i])
            data[:,i] = data[:,i] - maximum
        i += 1

    zerobackground = abs(data)
    
    return zerobackground

def Abel(data):
    data_transpose = data.transpose()
    abel_1 = abel.Transform(data_transpose, direction='inverse', method='hansenlaw').transform

    abel_final = abel_1.transpose()
    
    return abel_final
    

def plasmadens(wavel, s_pix, data):
    '''calculate plasma density (1:1 imaging) in m^3'''
    
    n_e = wavel * n_crit(wavel) * data / (np.pi * s_pix)
#    n_e = (n_crit * ((wavel * data / (2* np.pi)) + (wavel**2 * data**2 / (2* np.pi)**2))) / s_pix
    
    return n_e
    
def tilt_angle(data,x_ax,upper):
    peak = np.argmax(data, axis=0) if upper else np.argmin(data, axis=0)
    p = np.polyfit(x_ax, peak, 1)
    angle = np.arctan(p[0])
    return angle

def rotate(data, angle):
    c, s = np.cos(angle), np.sin(angle)
    M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return warp(data, ProjectiveTransform(matrix=M), cval=np.nan)