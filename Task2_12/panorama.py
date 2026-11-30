#####TUWIEN - CV: Task2 - Image Stitching
#####*********+++++++++*******++++ 12
from typing import List
from scipy import ndimage
import matplotlib.pyplot as plt
import numpy as np
import cv2


def get_simple(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Stitch the final panorama with the calculated panorama extents
    by transforming every image to the same coordinate system as the center image. Use the dot product
    of the translation matrix 'T' and the homography per image 'H' as transformation matrix.
    HINT: cv2.warpPerspective(..), cv2.addWeighted(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) panorama image ([height x width x 3])
    """
    
    # student_code start
    result = np.zeros((height, width, 3), dtype=images[0].dtype)

    count = np.zeros((height, width), dtype=np.uint16)

    for image, homography in zip(images, H):

        M = np.matmul(T, homography)

        warped = cv2.warpPerspective(image, M, (width, height))

        source_mask = np.ones(image.shape[:2], dtype=np.uint8) * 255

        warped_mask = cv2.warpPerspective(source_mask, M, (width, height), flags=cv2.INTER_NEAREST)

        valid = warped_mask > 0

        overlap = valid & (count > 0)

        new_pixels = valid & (count == 0)

        result[new_pixels] = warped[new_pixels]

        previous_counts = np.unique(count[overlap])

        for n in previous_counts:
            selected = overlap & (count == n)

            alpha_old = float(n) / (n + 1)
            alpha_new = 1.0 / (n + 1)

            result[selected] = cv2.addWeighted(result[selected], alpha_old, warped[selected], alpha_new, 0)

        count[valid] += 1
    # student_code end

    return result


def get_blended(images: List[np.ndarray], width: int, height: int, H: List[np.ndarray], T: np.ndarray) -> np.ndarray:
    """
    Use the equation from the assignment description to overlay transformed
    images by blending the overlapping colors with the respective alpha values
    HINT: ndimage.distance_transform_edt(..)
    
    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    width : int
        width of panorama (in pixel)
    height : int
        height of panorama (in pixel)
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])
    T : np.ndarray
        translation matrix for panorama ([3 x 3])

    Returns
    ---------
    np.ndarray
        (result) blended panorama image ([height x width x 3])
    """
    
    # student_code start
    weighted_sum = np.zeros((height, width, 3), dtype=np.float32)

    alpha_sum = np.zeros((height, width), dtype=np.float32)

    for image, homography in zip(images, H):

        img_height, img_width = image.shape[:2]

        mask = np.ones((img_height, img_width), dtype=np.uint8)

        mask[0, :] = 0
        mask[-1, :] = 0
        mask[:, 0] = 0
        mask[:, -1] = 0

        alpha = ndimage.distance_transform_edt(mask).astype(np.float32)

        max_alpha = np.max(alpha)

        if max_alpha > 0:
            alpha /= max_alpha
        else:
            alpha = np.ones((img_height, img_width), dtype=np.float32)

        M = np.matmul(T, homography)

        warped_image = cv2.warpPerspective(
            image.astype(np.float32),
            M,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        warped_alpha = cv2.warpPerspective(
            alpha,
            M,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        warped_alpha = np.clip(warped_alpha, 0.0, 1.0)

        weighted_sum += (warped_image * warped_alpha[:, :, np.newaxis])

        alpha_sum += warped_alpha

    result = np.zeros_like(weighted_sum)

    np.divide(
        weighted_sum,
        alpha_sum[:, :, np.newaxis],
        out=result,
        where=alpha_sum[:, :, np.newaxis] > 1e-8
    )

    output_dtype = images[0].dtype

    if np.issubdtype(output_dtype, np.integer):
        dtype_info = np.iinfo(output_dtype)

        result = np.clip(np.rint(result), dtype_info.min, dtype_info.max).astype(output_dtype)
    # student_code end

    return result
