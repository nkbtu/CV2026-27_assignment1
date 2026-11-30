#####TUWIEN - CV: Task2 - Image Stitching
#####*********+++++++++*******++++ 12
from typing import List, Tuple
from numpy.linalg import inv
import numpy as np
import mapping
import random
import cv2


def get_geometric_transform(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Calculate a homography from the first set of points (p1) to the second (p2)

    Parameters
    ----------
    p1 : np.ndarray
        first set of points
    p2 : np.ndarray
        second set of points
    
    Returns
    ----------
    np.ndarray
        homography from p1 to p2
    """

    num_points = len(p1)
    A = np.zeros((2 * num_points, 9))
    for p in range(num_points):
        first = np.array([p1[p, 0], p1[p, 1], 1])
        A[2 * p] = np.concatenate(([0, 0, 0], -first, p2[p, 1] * first))
        A[2 * p + 1] = np.concatenate((first, [0, 0, 0], -p2[p, 0] * first))
    U, D, V = np.linalg.svd(A)
    H = V[8].reshape(3, 3)

    # homography from p1 to p2
    return (H / H[-1, -1]).astype(np.float32)


def get_transform(kp1: List[cv2.KeyPoint], kp2: List[cv2.KeyPoint], matches: List[cv2.DMatch]) -> Tuple[np.ndarray, List[int]]:
    """
    Estimate the homography between two set of keypoints by implementing the RANSAC algorithm
    HINT: random.sample(..), transforms.get_geometric_transform(..), cv2.perspectiveTransform(..)

    Parameters
    ----------
    kp1 : List[cv2.KeyPoint]
        keypoints left image ([number_of_keypoints] - KeyPoint)
    kp2 :  List[cv2.KeyPoint]
        keypoints right image ([number_of_keypoints] - KeyPoint)
    matches : List[cv2.DMatch]
        indices of matching keypoints ([number_of_matches] - DMatch)
    
    Returns
    ----------
    np.ndarray
        homographies from left (kp1) to right (kp2) image ([3 x 3] - float)
    List[int]
        inliers : list of indices, inliers in 'matches' ([number_of_inliers x 1] - int)
    """

    # student_code start
    N = 1000
    T = 5.0

    pts1 = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float32)
    pts2 = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float32)

    pts1_reshaped = pts1.reshape(-1, 1, 2)

    best_inliers = []

    for _ in range(N):
        sample_idx = random.sample(range(len(matches)), 4)
        sample_p1 = pts1[sample_idx]
        sample_p2 = pts2[sample_idx]

        H_cand = get_geometric_transform(sample_p1, sample_p2)

        if not np.isfinite(H_cand).all():
            continue

        transformed_pts1 = cv2.perspectiveTransform(pts1_reshaped, H_cand).reshape(-1, 2)

        distances = np.linalg.norm(transformed_pts1 - pts2, axis=1)

        current_inliers = np.where(distances < T)[0].tolist()

        if len(current_inliers) > len(best_inliers):
            best_inliers = current_inliers

    inliers = best_inliers
    trans = get_geometric_transform(pts1[inliers], pts2[inliers])
    # student_code end

    return trans, inliers


def to_center(desc: List[np.ndarray], kp: List[cv2.KeyPoint]) -> List[np.ndarray]:
    """
    Prepare all homographies by calculating the transforms from all other images
    to the reference image of the panorama (center image)
    First use mapping.calculate_matches(..) and get_transform(..) to get homographies between
    two consecutive images from left to right, then calculate and return the homographies to the center image
    HINT: inv(..), pay attention to the matrix multiplication order!!
    
    Parameters
    ----------
    desc : List[np.ndarray]
        list of descriptors ([number_of_images x num_of_keypoints, 128] - float)
    kp : List[cv2.KeyPoint]
        list of keypoints ([number_of_images x number_of_keypoints] - KeyPoint)
    
    Returns
    ----------
    List[np.ndarray]
        (H_center) list of homographies to the center image ( [number_of_images x 3 x 3] - float)
    """

    # student_code start
    num_images = len(desc)

    center = num_images // 2

    H_pair = []

    for i in range(num_images - 1):
        matches = mapping.calculate_matches(desc[i], desc[i + 1])

        H, inliers = get_transform(kp[i], kp[i + 1], matches)
        H_pair.append(H)

    H_center = [None] * num_images

    H_center[center] = np.eye(3, dtype=np.float32)

    for i in range(center - 1, -1, -1):
        # H_pair[i]: image i -> image i+1
        # H_center[i+1]: image i+1 -> center
        H_center[i] = np.matmul(H_center[i + 1], H_pair[i])

    for i in range(center + 1, num_images):
        # inv(H_pair[i-1]): image i -> image i-1
        # H_center[i-1]: image i-1 -> center
        H_center[i] = np.matmul(H_center[i - 1], inv(H_pair[i - 1]))

    for i in range(num_images):
        if abs(H_center[i][2, 2]) > 1e-12:
            H_center[i] = H_center[i] / H_center[i][2, 2]

        H_center[i] = H_center[i].astype(np.float32)
    # student_code end

    return H_center


def get_panorama_extents(images: List[np.ndarray], H: List[np.ndarray]) -> Tuple[np.ndarray, int, int]:
    """
    Calculate the extent of the panorama by transforming the corners of every image
    and geht the minimum and maxima in x and y direction, as you read in the assignment description.
    Together with the panorama dimensions, return a translation matrix 'T' which transfers the
    panorama in a positive coordinate system. Remember that the origin of opencv images is in the upper left corner
    HINT: cv2.perspectiveTransform(..)

    Parameters
    ----------
    images : List[np.ndarray]
        list of images
    H : List[np.ndarray]
        list of homographies to center image ([number_of_images x 3 x 3])

    Returns
    ---------
    np.ndarray
        T : transformation matrix to translate the panorama to positive coordinates ([3 x 3])
    int
        width of panorama (in pixel)
    int
        height of panorama (in pixel)
    """

    # student_code start
    if len(images) == 0 or len(images) != len(H):
        raise ValueError("Images and homographies must contain the same nonzero number of elements.")

    all_corners = []

    for image, homography in zip(images, H):
        img_height, img_width = image.shape[:2]

        corners = np.array(
            [[0, 0],
             [img_width, 0],
             [img_width, img_height],
             [0, img_height]],
            dtype=np.float32
        ).reshape(-1, 1, 2)

        transformed_corners = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)

        all_corners.append(transformed_corners)

    all_corners = np.concatenate(all_corners, axis=0)

    min_x = np.floor(np.min(all_corners[:, 0]))
    min_y = np.floor(np.min(all_corners[:, 1]))
    max_x = np.ceil(np.max(all_corners[:, 0]))
    max_y = np.ceil(np.max(all_corners[:, 1]))

    width = int(max_x - min_x)
    height = int(max_y - min_y)

    T = np.array(
        [[1, 0, abs(min_x)],
         [0, 1, abs(min_y)],
         [0, 0, 1]],
        dtype=np.float32
    )
    # student_code end

    return T, width, height
