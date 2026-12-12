# python -m pip install opencv-python
import cv2
from dataclasses import dataclass

@dataclass
class CheckResult:
    name : str
    passed : bool
    value : float
    reason : str

class BaseCheck:
    def __init__(self,name,threshold):
        self.name = name
        self.threshold = threshold

class BlurCheck(BaseCheck):
    def run(self,image):
        score = blur_score(image)
        passed = score>=self.threshold
        if passed:
            reason = 'sharp'
        else:
            reason = f'blurry (score :{score:.1f} < {self.threshold})'
        return CheckResult(name = self.name,passed=passed,value = score,reason = reason)

class ResolutionCheck(BaseCheck):
    def run(self,image):
        height,width,_ = image.shape
        shorter_side = min(height,width)
        passed = shorter_side >= self.threshold
        if passed:
            reason = 'Image has enough pixels in both Height and Width'
        else:
            reason  = f'small image (Resolution :{height}x{width} < {self.threshold})'
        return CheckResult(name = self.name,passed = passed,value = shorter_side,reason = reason)


    

def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f'could not read image:{path}')
    return image

def blur_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray,cv2.CV_64F)
    return float(laplacian.var())

def check_blur(image,threshold = 100.0):
    return BlurCheck('blur',threshold).run(image)


