import cv2
import numpy as np

def read_file(filename):
    """Read and display the input image with error handling"""
    img = cv2.imread(filename)
    if img is None:
        print(f"Error: Could not read image {filename}")
        return None
    cv2.imshow('Original Image', img)
    cv2.waitKey(0)
    return img

def color_quantization(img, k):
    """Reduce color palette using k-means clustering"""
   
    data = np.float32(img).reshape((-1, 3))
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)

    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    quantized = centers[labels.flatten()].reshape(img.shape)
    
    return quantized

def edge_mask(img, line_size, blur_value):
    """Create edge mask with adaptive thresholding"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, blur_value)
    
    edges = cv2.adaptiveThreshold(gray_blur, 255, 
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                cv2.THRESH_BINARY_INV, 
                                line_size, blur_value)
    return edges

def create_cartoon(img, line_size=9, blur_value=9, total_color=8, d=9, sigma_color=150, sigma_space=150):
    """Main function to create cartoon effect"""
    
    quantized = color_quantization(img, total_color)
    cv2.imshow('Final Cartoon Effect', quantized)
    cv2.waitKey(0)

    smoothed = cv2.bilateralFilter(quantized, d=d, 
                                 sigmaColor=sigma_color, 
                                 sigmaSpace=sigma_space)
    cv2.imshow('Smoothed Colors', smoothed)
    cv2.waitKey(0)
    
    cartoon = cv2.bitwise_and(smoothed, smoothed, mask=edges)
    
    kernel = np.array([[-1, -1, -1], 
                      [-1, 9, -1], 
                      [-1, -1, -1]])
    cartoon = cv2.filter2D(cartoon, -1, kernel)
    
    cartoon = cv2.convertScaleAbs(cartoon, alpha=1.1, beta=10)
    
    return cartoon

if __name__ == "__main__":
    filename = 'Bruce_Lee_-_02.webp'
    img = read_file(filename)
    
    if img is not None:
        cartoon = create_cartoon(img, 
                                line_size=9, 
                                blur_value=9, 
                                total_color=8)
        cv2.waitKey(0)
        cv2.imwrite('cartoon_enhanced.jpg', cartoon)
        cv2.destroyAllWindows()
