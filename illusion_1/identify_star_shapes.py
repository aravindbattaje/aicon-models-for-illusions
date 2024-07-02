from collections import OrderedDict
import cv2
import numpy as np

templ_plusstar_filled_hsv = cv2.cvtColor(cv2.imread('star_templates/plusstar_filled.PNG'), cv2.COLOR_BGR2HSV)
templ_plusstar_outline_hsv = cv2.cvtColor(cv2.imread('star_templates/plusstar_outline.PNG'), cv2.COLOR_BGR2HSV)
templ_crossstar_filled_hsv = cv2.cvtColor(cv2.imread('star_templates/crossstar_filled.PNG'), cv2.COLOR_BGR2HSV)
templ_crossstar_outline_hsv = cv2.cvtColor(cv2.imread('star_templates/crossstar_outline.PNG'), cv2.COLOR_BGR2HSV)

height_img, width_img, _ = templ_plusstar_filled_hsv.shape
# TODO: assert all images have the same shape!!!

templ_plusstar_filled = templ_plusstar_filled_hsv[:, :, 2]
templ_plusstar_outline = templ_plusstar_outline_hsv[:, :, 2]
templ_crossstar_filled = templ_crossstar_filled_hsv[:, :, 2]
templ_crossstar_outline = templ_crossstar_outline_hsv[:, :, 2]
templates = [
    templ_plusstar_filled,
    templ_plusstar_outline,
    templ_crossstar_filled,
    templ_crossstar_outline
]

# masks = {
#     'plusstar': cv2.threshold(cv2.cvtColor(templ_plusstar_filled, cv2.COLOR_BGR2HSV)[:, :, 1], 2, 255, cv2.THRESH_BINARY)[1],
#     'crossstar': cv2.threshold(cv2.cvtColor(templ_crossstar_filled, cv2.COLOR_BGR2HSV)[:, :, 1], 2, 255, cv2.THRESH_BINARY)[1]
# }
masks = {
    'plusstar': cv2.threshold(templ_plusstar_filled_hsv[:, :, 1], 2, 255, cv2.THRESH_BINARY)[1],
    'crossstar': cv2.threshold(templ_crossstar_filled_hsv[:, :, 1], 2, 255, cv2.THRESH_BINARY)[1]
}

# NOTE these indices mapping only work for the 
# mapping above in templates list
# If changing above, change here and vice versa
star_shapes_enum = {
    0: 'plusstar_filled',
    1: 'plusstar_outline',
    2: 'crossstar_filled',
    3: 'crossstar_outline'
}

# Extract normalized central moments for the outlines
# to use as a reference later
_outlines_index_list = [1, 3]
central_moments_of_outlines = OrderedDict()
for ix in _outlines_index_list:
    templ = templates[ix]
    _, img_thresh = cv2.threshold(templ, 150, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Only extracting ONE contour assuming there will only be one shape
    # In future: If more than two then change RETR_EXTERNAL and process hierarchy
    contours, _ = cv2.findContours(img_thresh, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE)
    reduced_contour = cv2.approxPolyDP(contours[0], 0.01 * cv2.arcLength(contours[0], True), True)
    half_shape_reduced_contour = reduced_contour[:5]
    moms = cv2.moments(half_shape_reduced_contour)

    moms_central_moments_packed = [
        moms['m00']/(height_img*width_img), # scaled for image size
        moms['nu11'],
        # moms['nu02'],
        # moms['nu20'],
        moms['nu12'],
        moms['nu21'],
        moms['nu03'],
        moms['nu30']
    ]
    central_moments_of_outlines[ix] = moms_central_moments_packed


def detect_single_star_shapes(img, threshold=0.4):
    """
    img: Only one channel of image (in direct case, value channel)
    Threshold: [-1, 1]
    """
    if img.ndim == 3:
        # assert img.shape[2] == 3, 'Bad image input'
        # TODO: Add 3-channel support
        raise TypeError('3 channels support removed currently')
    elif img.ndim == 2:
        # assert img.shape[2] == 1, 'Bad image input'
        img_single_channel = img
    else:
        raise TypeError('Bad image input')
    ret = []

    # First try template matching
    for ix, templ in enumerate(templates):
        res = cv2.matchTemplate(img_single_channel, templ, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        # print(min_val, min_loc, max_val, max_loc)
        abs_max_val = max(abs(min_val), abs(max_val))
        if abs_max_val == abs(max_val):
            abs_max_loc = max_loc
        else:
            abs_max_loc = min_loc
        if (abs_max_val > threshold):
            top_left = abs_max_loc
            dims = templ.shape[:2][::-1]
            center_x, center_y = top_left[0] + dims[0] / 2, top_left[1] + dims[1] / 2
            # print(center_x, center_y)

            # Return type as ID, centroid, distance measure 
            # NOTE: distance is zero when perfect match found
            ret.append([ix, (center_x, center_y), 0])

    # Next try contour finding
    if len(ret) == 0:
        _, img_thresh = cv2.threshold(
            img_single_channel, 150, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)


        # WARNING: below is very very very ad-hoc. Below are some heuristics
        # employed that may bite you in the back later. So beware of these!!
        #
        # 1. Distance calculation
        #   In theory, you should be able to reconstruct
        #   a shape from its moments, given sufficiently high order ones. So you
        #   can theoretically rely on the moments as parameters to specify some
        #   sort of distance between variations of a shape (rotation, size, morph etc)
        #   The way to derive distance requires deeper constraints/prior knowledge
        #   about the expected shape. So, we rely on heuristic ones. All the
        #   straight-forward ones, e.g., L2, L1 distance between paramters
        #   have been tried but result in very unintuitive distances. Below
        #   seems to work fine for the rotaion, and size variations.
        # 2. Symmetry
        #   Symmetry in shape seems to wreak havoc with almost any distance measurement
        #   relying on 1-3rd order moments. So we artificially make the moment calculation
        #   for shape asymmetric by dividing the shape in half. This can be accomplished
        #   for the star by getting the first 5 corners (assuming a star constructed by 8 vertices)
        #   The downside is the way you start counting the first five can decide how the
        #   shape is perceived. So far, with OpenCV 4.6.0, finding contours is consistent
        #   with top-left(?) start.
        # 3. Affinity towards crossstar, and CCW rotations
        #   Despite the countless hacks and adhoc methods, a plusstar morphed towards 
        #   crossstar will be "nearer" to crossstar sooner than desired IF rotated in
        #   the CW direction. So for example, +4 degree rotation of plusstar is plusstar,
        #   but +5 degree will switch to crossstar! This problem doesn't exist in the CCW
        #   direction. So for plusstar prefer CCW rotations!!


        # Only extracting ONE contour assuming there will only be one shape
        # In future: If more than two then change RETR_EXTERNAL and process hierarchy
        contours, _ = cv2.findContours(img_thresh, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE)
        # Found a single shape!
        if len(contours) == 1:
            # Is that shape a star though? Which star then?

            reduced_contour = cv2.approxPolyDP(contours[0], 0.01 * cv2.arcLength(contours[0], True), True)

            half_shape_reduced_contour = reduced_contour[:5]
            moms = cv2.moments(half_shape_reduced_contour)

            # Hu moms doesn't serve any purpose now. Saved here for posterity
            # hu_moms = cv2.HuMoments(moms)
            # hu_moms = hu_moms + 1e-60 # For numerical stability

            # DEBUG
            # output = img_single_channel.copy()
            # cv2.drawContours(output, [half_shape_reduced_contour], -1, (0, 255, 0), -1)
            # cv2.imshow('t', output)
            # cv2.waitKey()

            # For posterity, central moments and hu moments are stored
            # as comments. Normalized central moments (in the below combination)
            # seems to work fine for the stars
            moms_central_moments_packed = [
                moms['m00']/(height_img*width_img), # scaled for image size
                # moms['mu11'],
                # moms['mu02'],
                # moms['mu20'],
                # moms['mu12'],
                # moms['mu21'],
                # moms['mu03'],
                # moms['mu30']

                moms['nu11'],
                # moms['nu02'],
                # moms['nu20'],
                moms['nu12'],
                moms['nu21'],
                moms['nu03'],
                moms['nu30']
                
                # hu_moms[0],
                # hu_moms[1],
                # hu_moms[2],
                # hu_moms[3],
                # hu_moms[4],
                # hu_moms[5],
                # hu_moms[6],
            ]
            
            mom_dists = []
            for ix in central_moments_of_outlines:
                # An adhoc way of calculating distance
                # "area distance" and distance based on central moments
                area_dist = np.abs(
                    moms_central_moments_packed[0] - central_moments_of_outlines[ix][0]) * 1e0
                # print(area_dist)
                
                templ_contour_modified_moments = np.log10(np.abs(central_moments_of_outlines[ix][1:]))
                templ_contour_modified_moments = np.copysign(templ_contour_modified_moments, central_moments_of_outlines[ix][1:])
                this_contour_modified_moments = np.log10(np.abs(moms_central_moments_packed[1:]))
                this_contour_modified_moments = np.copysign(this_contour_modified_moments, moms_central_moments_packed[1:])

                # L2 distance is bad for this purpose!
                # central_moments_dist = np.linalg.norm(
                #     templ_contour_modified_moments - this_contour_modified_moments)

                central_moments_dist = np.abs(
                    templ_contour_modified_moments - this_contour_modified_moments).sum()

                # print(central_moments_dist)
                mom_dists.append(area_dist + central_moments_dist)

            min_dist_loc = np.argmin(mom_dists)
            # print(mom_dists, min_dist_loc)

            # some threshold to prevent matching with wildly different shapes
            if mom_dists[min_dist_loc] < 5e2:
                type_ix = list(central_moments_of_outlines.keys())[min_dist_loc]

                # Return type as ID, centroid, distance measure 
                # ret.append([type_ix, (moms['m10']/moms['m00'], moms['m01']/moms['m00']), mom_dists[min_dist_loc]])
                full_shape_moms = cv2.moments(reduced_contour)
                ret.append([type_ix, (
                    full_shape_moms['m10']/full_shape_moms['m00'],
                    full_shape_moms['m01']/full_shape_moms['m00']),
                    mom_dists[min_dist_loc]])

    return ret

# Can extend to detect multiple stars

if __name__ == "__main__":
    img = cv2.cvtColor(cv2.imread('input_stimuli/initial_stimulus_original.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    print('Multiple stars (initial stimuli):', detect_single_star_shapes(img))

    # Uncomment relevant test image
    test_img = cv2.cvtColor(cv2.imread('input_stimuli/outline_1.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    # test_img = cv2.cvtColor(cv2.imread('input_stimuli/outline_2.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    print('Single star (outline):', detect_single_star_shapes(test_img))

    # Uncomment relevant test image
    # test_img_2 = cv2.cvtColor(cv2.imread('input_stimuli/outline_1_plus5deg.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    # test_img_2 = cv2.cvtColor(cv2.imread('input_stimuli/outline_2_neg5deg.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    # test_img_2 = cv2.cvtColor(cv2.imread('input_stimuli/outline_1_150percent.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    # test_img_2 = cv2.cvtColor(cv2.imread('input_stimuli/outline_2_150percent.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    test_img_2 = cv2.cvtColor(cv2.imread('input_stimuli/temp_outline_1.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    # test_img_2 = cv2.cvtColor(cv2.imread('input_stimuli/temp_outline_2.PNG'), cv2.COLOR_BGR2HSV)[:, :, 2]
    print('Single star MODIFIED (outline):',detect_single_star_shapes(test_img_2))
