import numpy as np
import pytest
import cv2
from image_qa.checks import check_blur,blur_score,ResolutionCheck

def make_flat(size=100):
    return np.full((size,size,3),128,dtype=np.uint8)

def test_flat_image_is_blurry():
    # 1. A featureless gray square must FAIL, with score exactly 0.
    result = check_blur(make_flat())
    assert result.passed is False
    assert result.value == pytest.approx(0.0)

def make_checkerboard(size=200,square=20):
    rows = (np.arange(size) // square) % 2
    board = (rows[:, None] ^ rows[None,:]) * 255
    gray = board.astype(np.uint8)
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)

def test_sharp_image_passes():
    # 2. A checkerboard full of edges must PASS, labeled 'blur'.
    result = check_blur(make_checkerboard())
    assert result.passed is True
    assert result.name == 'blur'

def make_blurry(image,ksize=31):
    return cv2.GaussianBlur(image, (ksize,ksize),0)

def test_blurry_image_fails():
    # 3. The SAME checkerboard, blurred, must now FAIL: proves the tool reacts to blur, not to pattern.
    result = check_blur(make_blurry(make_checkerboard()))
    assert result.passed is False
    assert 'blurry' in result.reason

def test_sharp_scores_higher_than_blurry():
    # 4. The RAW score (no threshold) must rank sharp above blurred: proves the measurement itself works.
    sharp = make_checkerboard()
    assert blur_score(sharp) > blur_score(make_blurry(sharp))

def make_image(height=100,width=100):
    return np.full((height,width,3),128,dtype = np.uint8)

def test_extract_threshold_passes():
    #A image with any one side lesser than threshold must fail.
    result = ResolutionCheck('resolution',(100)).run(make_image())
    assert result.passed is True
    assert 'Image has enough pixels' in result.reason


@pytest.mark.parametrize("height,width,expected",[
    (1,1,False),
    (2000,50,False),
    (50,2000,False),
    (2000,2000,True)
])
def test_check_height_width(height,width,expected):
    result = ResolutionCheck('resolution',(100)).run(make_image(height,width))
    assert result.passed is expected


    