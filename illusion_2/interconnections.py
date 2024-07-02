# Author: Aravind Battaje

import logging

import numpy as np
import torch

# This file has definitions of implicit functions as constraints, that connect multiple quantities. 
# The function definitions should be independent of the manner
# the quantities are available (e.g., as a state of a filter, sensory input, etc.)
# 
# In the simplest case, an implicit function constraint f() is a function 
# that takes in 2 quantities x and y and returns a value f(x, y), 
# with the goal of whoever uses this constraint to bring f(x, y) to 0.
# That is, the constraint is satisfied when f(x, y) = 0.
#
# An example constraint is between the mean of two interconnected filters
# That is, if the mean of filter 1 is x and the mean of filter 2 is y, then
# the constraint is f(x, y) = x - y = 0. This is a simple example of a constraint
# that can be used to bring the means of the two filters to be the same.
#
# In the general case, an implicit function can take N inputs.
# 
# NOTE: Below are the _constraints_ for defining implicit functions as constraints
#   - It should be a state-less (pure) function
#   - It may take in any number of inputs 
#     (this helps e.g., when the mean of a filter is split into multiple parts
#      or there are parameters that don't explicitly relate the quantities)
#       - For better readability, inputs should have suffix _in
#       - For better readability, params have no suffix
#   - It should return only one output

def object_motion_lumderivs_constraint(dXdt_in, dldX_in, dldt_in, del_l_in):
    """Motion luminance derivative constraint expressed for objects
    """
    # dldX * dXdt + dldt = del_l
    constraint = torch.dot(dldX_in, dXdt_in) + dldt_in - del_l_in
    return constraint

def object_luminance_constancy_constraint(dXdt_in, dldX_in, dldt_in):
    """Brightness constancy constraint expressed for objects
    
    This is derived from the brightness constancy constraint for pixels,
    which is dldX * dXdt + dldt = 0, where dXdt is the velocity of the pixel,
    dldX is the gradient of the luminance of the pixel, and dLdt is the
    temporal derivative of the luminance of the pixel.

    Here, the same quantities apply to an object.
    """
    constraint = torch.dot(dldX_in, dXdt_in) + dldt_in
    return constraint