 #!/usr/bin/env python
# -*- coding: utf-8 -*-

"""This library has been developed by 

Till Leissner (till@mci.sdu.dk) 

as part of the course Optimisation and Image processing, 2024
at the University of Southern Denmark.


"""

import matplotlib.pyplot as plt     # for plotting
import matplotlib.image as mpimg    # for image handling and plotting
import numpy as np                  # for all kinds of (accelerated) matrix / numerical operations
import plotly.graph_objects as go
from ipywidgets import interact, interactive, fixed, interact_manual
import ipywidgets as widgets 
from ttictoc import tic,toc
import time
import scipy.ndimage as sc
import myoiplib.imageprocessing as ip


### Utility function for data type conversion

# Function to check and convert an image to uint8 if necessary
def ensure_uint8(image):
    """
    Ensures that the input image is of type uint8.

    This function checks the data type of the input image. If the image is already of type `uint8`, 
    no conversion is performed. For images of other types (such as `float32` or `float64`), the image 
    is scaled and converted to `uint8`. It assumes that images of type `float32` or `float64` 
    have pixel values in the range [0, 1], and scales them to the range [0, 255]. The values are 
    clipped to stay within the valid range before casting to `uint8`.

    Parameters:
    ----------
    image : np.ndarray
        The input image, which can be of any data type (e.g., `float32`, `float64`, `uint16`).

    Returns:
    -------
    np.ndarray
        A NumPy array representing the image, guaranteed to be of type `uint8`, with pixel values 
        in the range [0, 255].
    """
    if image.dtype == np.uint8:
        # Image is already of type uint8, no conversion needed
        return image
    else:
        # Convert to uint8 by normalizing the image to [0, 255] and casting
        # Assume the image has values in [0, 1] if it's a float
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = image * 255  # Scale float image to 0-255 range
        # Clip any out-of-bounds values and convert to uint8
        return np.clip(image, 0, 255).astype(np.uint8)
    
   

# Function to check and convert an image to float32 if necessary
def ensure_float32(image):
    """
    Ensures that the input image is of type float32.

    This function checks the data type of the input image. If the image is already of type `float32`, 
    no conversion is performed. If the image is of type `uint8` (with pixel values in the range [0, 255]), 
    it is converted to `float32` and normalized to the range [0, 1]. For any other data types, 
    the image is cast to `float32` without further normalization.

    Parameters:
    ----------
    image : np.ndarray
        The input image, which can be of any data type (e.g., `uint8`, `float32`, `float64`).

    Returns:
    -------
    np.ndarray
        A NumPy array representing the image, guaranteed to be of type `float32`, 
        with values normalized to the range [0, 1] if the input was `uint8`.
    """
    if image.dtype == np.float32:
        # Image is already of type float32, no conversion needed
        return image
    elif image.dtype == np.uint8:
        # Convert uint8 image to float32 and normalize to the range [0, 1]
        return image.astype(np.float32) / 255.0
    else:
        # For other types, convert directly to float32 (assuming already in range [0, 1])
        return image.astype(np.float32)


### Exercises 2


def load_image_as_uint8(image_path):
    """
    Loads an image from the specified file path and ensures that it is of type uint8.

    This function uses matplotlib's `imread` to load the image. Depending on the image format,
    the loaded image may be of type `float32` (with pixel values in the range [0, 1]) or `uint8` 
    (with pixel values in the range [0, 255]). If the image is not of type `uint8`, it is converted 
    to `uint8` by scaling the pixel values appropriately.

    Parameters:
    ----------
    image_path : str
        The file path of the image to be loaded.

    Returns:
    -------
    np.ndarray
        A NumPy array representing the image, guaranteed to be of type `uint8`, with pixel values
        in the range [0, 255].
    """
    img = mpimg.imread(image_path)  # Loads the image
    return ensure_uint8(img)


def plot_image(img):   
    plt.imshow(img)  # Display the image
    plt.axis('off')  # Remove axis ticks and labels
    plt.title("Original RGB Image")
    plt.show()


def get_RGB_channels(img):
    """
    Extracts the Red, Green, and Blue channels from an RGB image.

    This function takes an RGB image and returns the individual R, G, and B channels as separate arrays.
    It ensures that the input image is of type `uint8` before extracting the channels. If the input image 
    does not have three channels (i.e., is not an RGB image), an error message is printed.

    Parameters:
    ----------
    img : np.ndarray
        The input image, which is expected to be an RGB image (height x width x 3).

    Returns:
    -------
    img_Red : np.ndarray
        The Red channel of the image as a 2D array.
    
    img_Green : np.ndarray
        The Green channel of the image as a 2D array.
    
    img_Blue : np.ndarray
        The Blue channel of the image as a 2D array.

    Raises:
    -------
    ValueError
        If the input image is not an RGB image.
    """
    img = ensure_uint8(img)
    try:
        img_Red = img[:, :, 0]
        img_Green = img[:, :, 1]
        img_Blue = img[:, :, 2]
    except:
        print('Not a RGB image!')
        raise ValueError('The input image does not have three channels (RGB).')
    return img_Red, img_Green, img_Blue



def plot_rgb_channels(img_Red, img_Green, img_Blue):
    """
    Plots the Red, Green, and Blue channels of an image side by side.

    This function takes the individual R, G, and B channels of an image (as 2D arrays) 
    and plots them in a single figure. Each channel is displayed using its respective color map 
    (Reds, Greens, and Blues). The function ensures that each subplot is labeled and correctly 
    displayed for easy comparison of the different channels.

    Parameters:
    ----------
    img_Red : np.ndarray
        A 2D array representing the Red channel of the image.

    img_Green : np.ndarray
        A 2D array representing the Green channel of the image.

    img_Blue : np.ndarray
        A 2D array representing the Blue channel of the image.

    Returns:
    -------
    fig : matplotlib.figure.Figure
        The figure object containing the plots.

    ax : np.ndarray of matplotlib.axes.Axes
        An array of the Axes objects corresponding to the plots for Red, Green, and Blue channels.
    """
    fig, ax = plt.subplots(1, 3, constrained_layout=True, figsize=(9, 4))

    # Plot the Red channel
    red_plot = ax[0].imshow(img_Red, cmap='Reds')
    ax[0].set_title('Red Channel')
    ax[0].set_xlabel('Red Intensity')
    fig.colorbar(red_plot, ax=ax[0])

    # Plot the Green channel
    green_plot = ax[1].imshow(img_Green, cmap='Greens')
    ax[1].set_title('Green Channel')
    ax[1].set_xlabel('Green Intensity')
    fig.colorbar(green_plot, ax=ax[1])

    # Plot the Blue channel
    blue_plot = ax[2].imshow(img_Blue, cmap='Blues')
    ax[2].set_title('Blue Channel')
    ax[2].set_xlabel('Blue Intensity')
    fig.colorbar(blue_plot, ax=ax[2])
    return fig, ax


# Convert RGB to grayscale using Averaging method
def rgb_to_grayscale_avg(img):
    img = ensure_float32(img)
    return np.mean(img, axis=2)


# Convert RGB to grayscale using Lightness method
def rgb_to_grayscale_lightness(img):
    img = ensure_float32(img)
    max_rgb = np.max(img, axis=2)
    min_rgb = np.min(img, axis=2)
    return (max_rgb + min_rgb) / 2


# Convert RGB to grayscale using Luminance method
def rgb_to_grayscale_luminance(img):
    img = ensure_float32(img)
    return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]


# Display grayscale images
def display_grayscale_images(img_int8):
    avg_img = rgb_to_grayscale_avg(img_int8)
    lightness_img = rgb_to_grayscale_lightness(img_int8)
    luminance_img = rgb_to_grayscale_luminance(img_int8)
    
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    axs[0].imshow(avg_img, cmap='gray')
    axs[0].set_title("Averaging Grayscale")
    axs[0].axis('off')
    
    axs[1].imshow(lightness_img, cmap='gray')
    axs[1].set_title("Lightness Grayscale")
    axs[1].axis('off')
    
    axs[2].imshow(luminance_img, cmap='gray')
    axs[2].set_title("Luminance Grayscale")
    axs[2].axis('off')
    
    plt.show()


def plot_grayscale_image(img, title="Grayscale Image"):
    """
    Plots a grayscale image using matplotlib.

    This function displays a 2D grayscale image using a gray colormap in matplotlib. 
    It also includes an optional title for the plot and a colorbar to show intensity values.

    Parameters:
    ----------
    img : np.ndarray
        A 2D NumPy array representing the grayscale image.
        
    title : str, optional
        The title for the plot (default is "Grayscale Image").

    Returns:
    -------
    fig : matplotlib.figure.Figure
        The figure object containing the plot.

    ax : matplotlib.axes.Axes
        The Axes object for the plot.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    grayscale_plot = ax.imshow(img, cmap='gray', vmin=0, vmax=255)  # Ensure the image is shown in grayscale
    ax.set_title(title)
    ax.axis('off')  # Hide the axes for better visualization
    fig.colorbar(grayscale_plot, ax=ax)  # Add colorbar to show intensity scale
    
    return fig, ax

### Exercises 02

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""This library has been developed by 

Till Leissner (till@mci.sdu.dk) 

as part of the course Optimisation and Image processing, 2024
at the University of Southern Denmark.


"""

import matplotlib.pyplot as plt     # for plotting
import matplotlib.image as mpimg    # for image handling and plotting
import numpy as np                  # for all kinds of (accelerated) matrix / numerical operations
import plotly.graph_objects as go


# Compute the histogram of a grayscale image
def compute_histogram(img):
    img=ensure_uint8(img)
    histogram = np.zeros(256)  # 256 levels for grayscale (0-255)
    #for pixel_value in img.flatten():
    #    histogram[int(pixel_value)] += 1
    for cnt in range(256):
        histogram[cnt] = np.sum(img==cnt)
    return histogram

# Compute cumulative histogram
def compute_cumulative_histogram(histogram):
    return np.cumsum(histogram)


def calculate_rgb_histogram(img):
    """
    Calculates the histogram for each of the RGB channels of an image.

    This function computes the histogram of pixel values for the Red, Green, and Blue channels
    of an RGB image. It returns the histogram counts for each channel, which can be further used 
    for visualization or analysis.

    Parameters:
    ----------
    img : np.ndarray
        A 3D NumPy array representing the RGB image (height x width x 3), where each channel
        has pixel values in the range [0, 255].

    Returns:
    -------
    hist_R : np.ndarray
        The histogram counts for the Red channel (256 bins, one for each intensity value from 0 to 255).
        
    hist_G : np.ndarray
        The histogram counts for the Green channel (256 bins, one for each intensity value from 0 to 255).
        
    hist_B : np.ndarray
        The histogram counts for the Blue channel (256 bins, one for each intensity value from 0 to 255).
    """
    img = ensure_uint8(img)  # Ensure the image is uint8 format
    # Calculate the histogram for each channel
    hist_R = compute_histogram(img[:, :, 0])
    hist_G = compute_histogram(img[:, :, 1])
    hist_B = compute_histogram(img[:, :, 2])
    return hist_R, hist_G, hist_B


def compute_cumulative_rgb_histogram(histogram):
    cum_hist_R = compute_cumulative_histogram(histogram[0])
    cum_hist_G = compute_cumulative_histogram(histogram[1])
    cum_hist_B = compute_cumulative_histogram(histogram[2])
    return cum_hist_R, cum_hist_G, cum_hist_B


# Compute integral image (summed-area table)
def compute_integral_image(image):
    image = ensure_uint8(image)
    integral_img = np.zeros(image.shape, dtype=np.uint32)  # Sum can be large, so use uint32
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            integral_img[i, j] = np.sum(image[0:i+1, 0:j+1])
    return integral_img

# Compute second-order integral image
def compute_second_order_integral_image(image):
    first_order_integral = compute_integral_image(image)
    second_order_integral = compute_integral_image(first_order_integral)
    return second_order_integral

# Plot the histogram
def plot_histogram(histogram):
    plt.bar(np.arange(256), histogram, color='gray')
    plt.title("Grayscale Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()


# Plot the cumulative histogram
def plot_cumulative_histogram(cum_histogram):
    plt.plot(cum_histogram, color='black')
    plt.title("Cumulative Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Cumulative Frequency")
    plt.show()


# Plot the integral image
def plot_integral_image(integral_img):
    plt.imshow(integral_img, cmap='gray')
    plt.title("Integral Image")
    plt.axis('off')
    plt.show()


def plot_all_hists_with_image(img, logscale=False,figsize=(9,5)):
    ''' 
    This function will create of figure containing the RGB channel histograms, 
    the luminosity histogram, the cumulative histogram of the luminocity channel.
    '''
    img = ensure_uint8(img)
    hists = calculate_rgb_histogram(img)
    imgLUM = rgb_to_grayscale_luminance(img)
    histLUM = compute_histogram(imgLUM)
    chistLUM = compute_cumulative_histogram(histLUM)
    x=np.linspace(0,len(histLUM)-1,len(histLUM))    
    
    fig, (ax1, ax2) = plt.subplots(2, constrained_layout=True, figsize=figsize)
    ax1.imshow(img)
    
    ax2.plot(histLUM, label='Lumosity Method',color='black')
    ax2.plot(hists[0], color='red', label='red channel')
    ax2.plot(hists[1], color='green', label='green channel')
    ax2.plot(hists[2], color='blue', label='blue channel')
    secaxy = ax2.twinx()
    secaxy.plot(chistLUM, color='purple', label='cumulative')

    ax2.legend()
    ax2.set_xlim(0, 255)
    ax2.fill_between(x, 0,histLUM, color='gray', alpha=.1)
    ax2.fill_between(x, 0,hists[0], color='red', alpha=.1)
    ax2.fill_between(x, 0,hists[1], color='green', alpha=.1)
    ax2.fill_between(x, 0,hists[2], color='blue', alpha=.1)
    
    ax1.set_title('Original image')
    ax2.set_title('Histograms')
    ax2.set_xlabel('intensity value')
    ax2.set_ylabel('no. of pixel')
    secaxy.set_ylabel('cumulative pixel')
    
    if logscale:
        ax2.set_yscale('log')
        ax2.set_ylim(100, (np.ceil(np.max((hists[0],hists[1],hists[2])))).astype(np.uint16))
    else:
        ax2.set_ylim(0, (np.ceil(np.max((hists[0],hists[1],hists[2])))).astype(np.uint16))
        
    plt.show()
    return fig


def plot_all_hists_with_image_plotly(img, logscale=False, figsize=(900, 500)):
    img = ensure_uint8(img)
    hists = calculate_rgb_histogram(img)
    imgLUM = rgb_to_grayscale_luminance(img)
    histLUM = compute_histogram(imgLUM)
    chistLUM = compute_cumulative_histogram(histLUM)
    x = np.linspace(0, len(histLUM) - 1, len(histLUM))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=histLUM, mode='lines', name='Luminosity Method', line=dict(color='black'), fill='tozeroy'))
    fig.add_trace(go.Scatter(x=x, y=hists[0], mode='lines', name='Red channel', line=dict(color='red'), fill='tozeroy'))
    fig.add_trace(go.Scatter(x=x, y=hists[1], mode='lines', name='Green channel', line=dict(color='green'), fill='tozeroy'))
    fig.add_trace(go.Scatter(x=x, y=hists[2], mode='lines', name='Blue channel', line=dict(color='blue'), fill='tozeroy'))
    fig.add_trace(go.Scatter(x=x, y=chistLUM, mode='lines', name='Cumulative', line=dict(color='purple'), yaxis='y2', fill='tozeroy'))
    fig.update_layout(
        title='Histograms with Original Image',
        xaxis_title='Intensity value',
        yaxis_title='No. of pixels',
        yaxis2=dict(title='Cumulative pixels', overlaying='y', side='right'),
        height=figsize[1],
        width=figsize[0],
        showlegend=True
    )
    
    if logscale:
        fig.update_yaxes(type='log')
    
    return fig


def plot_lum_hist_with_image(imgLUM, logscale=False, figsize=(9, 3)):
    """
    Plots the luminosity histogram and cumulative histogram alongside the original grayscale image.

    This function creates a figure containing the grayscale image, the luminosity histogram, 
    and the cumulative histogram of the luminosity channel.

    Parameters
    ----------
    imgLUM : np.ndarray
        The input grayscale image (luminosity channel).

    logscale : bool, optional
        If True, the y-axis of the histogram will be logarithmic (default is False).

    figsize : tuple, optional
        The size of the figure (default is (9, 3)).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object containing the plots.
    """
    # Compute histograms
    histLUM = compute_histogram(imgLUM)
    chistLUM = compute_cumulative_histogram(histLUM)
    x = np.linspace(0, len(histLUM) - 1, len(histLUM))

    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=figsize)
    
    # Plot the grayscale image
    ax1.imshow(imgLUM, cmap='gray')
    ax1.set_title('Original Image')
    ax1.axis('off')  # Hide axes for the image

    # Plot the luminosity histogram
    ax2.plot(x, histLUM, color='black', label='Luminosity Histogram')
    ax2.fill_between(x, 0, histLUM, color='gray', alpha=0.1)
    
    # Plot the cumulative histogram on a secondary y-axis
    secaxy = ax2.twinx()
    secaxy.plot(x, chistLUM, color='purple', label='Cumulative Histogram')
    secaxy.set_ylabel('Cumulative Pixel Count')

    # Set labels and titles
    ax2.set_xlim(0, 255)
    ax2.set_xlabel('Intensity Value')
    ax2.set_ylabel('Pixel Count')
    ax2.set_title('Histogram and Cumulative Histogram')
    
    # Set logarithmic scale if specified
    if logscale:
        ax2.set_yscale('log')
        ax2.set_ylim(100, np.ceil(np.max(histLUM)).astype(np.uint16))
    else:
        ax2.set_ylim(0, np.ceil(np.max(histLUM)).astype(np.uint16))

    # Add legends
    ax2.legend(loc='upper left')
    secaxy.legend(loc='upper right')

    plt.show()
    return fig

### Exercises 03

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""This library has been developed by 

Till Leissner (till@mci.sdu.dk) 

as part of the course Optimisation and Image processing, 2024
at the University of Southern Denmark.


"""

def adjust_brightness(imgINT,b=0):
    ''' This function takes an integer image and adds a constant to each pixel value '''
    imgINT = ensure_uint8(imgINT) 
    img_adjusted = (imgINT.astype('float32') + b)
    img_adjusted[img_adjusted>255] = 255
    img_adjusted[img_adjusted<0] = 0
    return img_adjusted.astype('uint8')

def adjust_contrast(imgINT,c=1):
    ''' This function takes an integer image and multiplies each pixel value with a floating point number '''
    imgINT = ensure_uint8(imgINT) 
    img_adjusted = (imgINT.astype('float32') * c)
    img_adjusted[img_adjusted>255] = 255
    img_adjusted[img_adjusted<0] = 0
    return img_adjusted.astype('uint8')

def adjust_brightness_and_contrast(imgINT,c=1,b=0):
    ''' This function takes an integer image and multiplies each pixel value with a floating point number '''
    imgINT = ensure_uint8(imgINT) 
    img_adjusted = (imgINT.astype('float32') * c) + b
    img_adjusted[img_adjusted>255] = 255
    img_adjusted[img_adjusted<0] = 0
    return img_adjusted.astype('uint8')


def plot_point_operations(img1,img2,figsize=(5,5), title="Point operations"):
    fig =  plt.figure(constrained_layout=True, figsize=figsize)
    fig.suptitle(title)
    gs = GridSpec(4, 2, figure=fig)
 
    
    ax1 = fig.add_subplot(gs[0:2, 0])
    ax2 = fig.add_subplot(gs[0:2, 1])
    ax3 = fig.add_subplot(gs[2,:])
    ax4 = fig.add_subplot(gs[3,:])
    
    ax1.imshow(img1, cmap='gray')
    ax2.imshow(img2, cmap='gray')
    ax1.set_title('Before')
    ax2.set_title('After')
    ax1.tick_params(left = False, right = False , labelleft = False,labelbottom = False, bottom = False)
    ax2.tick_params(left = False, right = False , labelleft = False,labelbottom = False, bottom = False)

    hist1 = compute_histogram(img1)
    chist1 = compute_cumulative_histogram(hist1)
    hist2 = compute_histogram(img2)
    chist2 = compute_cumulative_histogram(hist2)
    x=np.linspace(0,len(hist1)-1,len(hist1))   
    
    ax3.bar(x,hist1, label='before')
    ax3.bar(x,hist2, label='after')
    ax3.set_title('Histograms')
    #ax3.set_xlabel('intensity value')
    ax3.set_ylabel('number of counts')

    ax4.plot(chist1, label='before')
    ax4.plot(chist2, label='after')
    ax4.set_title('Cumulative Histograms')
    ax4.set_xlabel('intensity value')
    ax4.set_ylabel('cumul. noc')
    plt.legend()
    return fig

def invert_intensity(imgINT):
    ''' This function inverts an integer image '''
    imgINT = ensure_uint8(imgINT) 
    img_inverted = -imgINT + np.max(imgINT)
    return img_inverted

def threshold(imgINT, low):
    ''' This function turns an integer image into a binary using the lower threshold "low" '''
    imgINT = ensure_uint8(imgINT) 
    binary = np.zeros_like(imgINT).astype(bool)
    binary[imgINT>=low]=1
    return binary.astype('bool')

def auto_contrast(img):
    ''' This function operates on an integer image and calculates the autocontrast.'''
    img = ensure_uint8(img) 
    amax = np.iinfo(img.dtype).max
    amin = np.iinfo(img.dtype).min
    ahigh = np.max(img)
    alow = np.min(img)
    return (amin + (img.astype(np.float32)-alow) * (amax-amin)/(ahigh-alow)).astype(np.uint8)

def histogram_equalisation(img):
    ''' This function equalises the histogram'''
    img = ensure_uint8(img)
    imgEQ=np.zeros_like(img,dtype=np.float32)
    K = np.iinfo(img.dtype).max
    hist = compute_histogram(img)
    H = compute_cumulative_histogram(hist)
    MN = int(img.shape[0]*img.shape[1])    
    for u in range(img.shape[0]):
        for v in range(img.shape[1]):
             value = img[u,v]
             imgEQ[u,v] = (H[value]*(K-1)/MN)
    return imgEQ.astype(np.uint8)

### Exercises 04

def get_box_kernel(kernel_size,normalize=True):
    ''' This function creates a box kernel for linear filter'''
    kernel = np.ones(kernel_size)
    if normalize:
        kernel = kernel/np.sum(kernel)
    return kernel


def get_kernel_half_size(kernel):
    '''This function returns for each dimension the half width of the kernel minus the central element'''
    padsize = []
    for axislength in kernel.shape:
        padsize.append(int(np.ceil(axislength-1)/2))
    return padsize

def pad_image(imgINT, kernel, mode='reflect'):
    ''' Creates a padded version of the image'''
    padsize = get_kernel_half_size(kernel)
    img_padded = np.pad(imgINT,((padsize[0],padsize[0]),(padsize[1],padsize[1])),mode='reflect')
    return img_padded

def pedestrian_filter(imgINT, kernel, pad_mode='reflect'):
    ''' 
    Implements image filtering as pedestrian filter
    Weights are not supported
    '''
    img = ip.ensure_float32(imgINT)
    img = pad_image(img, kernel, mode=pad_mode)
    img_filtered = np.zeros_like(img,dtype=np.float32)
    padsize = get_kernel_half_size(kernel)
    for u in range(padsize[0],img.shape[0]-padsize[0],1):
        for v in range(padsize[1],img.shape[1]-padsize[1],1):
            for i in range(-padsize[0],padsize[0]+1):
                for j in range(-padsize[1],padsize[1]+1):
                    img_filtered[u,v]+=img[u+i,v+j]*kernel[i+padsize[0],j+padsize[1]]
    return ip.ensure_uint8(img_filtered[padsize[0]:-padsize[0],padsize[1]:-padsize[1]])


def pedestrian_filter_2loops(imgINT, kernel, pad_mode='reflect'):
    ''' 
    Implements image filtering as pedestrian filter
    Weights are not supported
    '''
    img=ip.ensure_float32(imgINT)
    img_filtered = np.zeros_like(img,dtype=np.float32)
    padsize = get_kernel_half_size(kernel)
    m, n = np.shape(img)
    img_pad = np.pad(img[:,:], ( padsize, ), mode=pad_mode)      
    for i in range(m): 
            for j in range(n):
                slice = img_pad[i:i++kernel.shape[0], j:j++kernel.shape[1]]
                img_filtered[i, j] = np.sum(kernel*slice)/np.sum(kernel)
    return ip.ensure_uint8(img_filtered)


def Gauss(filter_size, sigma):
    centre=np.floor_divide(filter_size,2)
    gauss=np.zeros((filter_size,filter_size))
    for x in range(filter_size):
        for y in range(filter_size):
            gauss[x,y]=np.exp(-((x-centre)**2+(y-centre)**2)/(2*sigma**2))
    return gauss/np.sum(gauss)

def Gauss_X_Y(filter_size, sigma):
    index=np.floor_divide(filter_size,2)
    gauss=np.zeros((filter_size,1))
    for x in range(filter_size):
        gauss[x,0]=np.exp(-((x-index)**2)/(2*sigma**2))         
    return np.transpose(gauss/np.sum(gauss))


def LoG(filter_size, sigma):
    index=np.floor_divide(filter_size,2)
    LoG=np.zeros((filter_size,filter_size))
    for x in range(filter_size):
        for y in range(filter_size):
            LoG[x,y]=-(1/sigma**4)*((x-index)**2 + (y-index)**2 - 2*sigma**2)*np.exp(-((x-index)**2+(y-index)**2)/(2*sigma**2))
    return LoG


def filter_image(imageINT,filter, mode='reflect'):
    ''' This function applies a filter to an intensity image of type uint8 and returns the image as uint8'''
    return  sc.convolve(img_as_uint(imageINT), filter.T, mode=mode)

