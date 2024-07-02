import torch

# First test with "vanilla" KF
print("Vanilla KF covariance update")
print("=============================")

def vanilla_kf_cov_update(H, P, R):
    """
    Kalman filter covariance update
    """
    Ht = H.t()
    PHt = P.mm(Ht)
    HPHt = H.mm(PHt)
    S = HPHt + R
    K = PHt.mm(torch.inverse(S))
    I = torch.eye(P.size(0))
    P_new = (I - K.mm(H)).mm(P)

    return K, P_new

# First, 1-D update
# State is [position, velocity]
H = torch.tensor([[0, 1.0]])
P = torch.eye(2)
R = torch.eye(1)
K, P_new = vanilla_kf_cov_update(H, P, R)
print("1-D update:")
print("K:", K)
print("P_new:", P_new)
print()

# Next, 2-D update
# Same state and noise, but multiple observation
H = torch.tensor([[0, 1.0], [0, 1.0]])
R = torch.eye(2)
K, P_new = vanilla_kf_cov_update(H, P, R)
print("2-D update:")
print("K:", K)
print("P_new:", P_new)
print()

# Finally, 3-D update
# Same state and noise, but multiple observation
H = torch.tensor([[0, 1.0], [0, 1.0], [0, 1.0]])
R = torch.eye(3)
K, P_new = vanilla_kf_cov_update(H, P, R)
print("3-D update:")
print("K:", K)
print("P_new:", P_new)
print()

# Now, the implicit way
print("Implicit KF covariance update")
print("=============================")

def implicit_kf_cov_update(H, F, P, R):
    """
    Kalman filter covariance update following implicit constraint
    """
    Ht = H.t()
    PHt = P.mm(Ht)
    HPHt = H.mm(PHt)
    
    Ft = F.t()
    RFt = R.mm(Ft)
    FRFt = F.mm(RFt)

    S = HPHt + FRFt

    K = PHt.mm(torch.inverse(S))
    I = torch.eye(P.size(0))
    P_new = (I - K.mm(H)).mm(P)

    return K, P_new

# First, 1-D update
# State is [position, velocity]
# Implicit constraint is Hx - z = 0
# Therefore, F = -I
H = torch.tensor([[0, 1.0]])
F = torch.eye(1) * -1
P = torch.eye(2)
R = torch.eye(1)
K, P_new = implicit_kf_cov_update(H, F, P, R)
print("1-D update:")
print("K:", K)
print("P_new:", P_new)
print()

# Next, 2-D update
# Same state and noise, but multiple observation
H = torch.tensor([[0, 1.0], [0, 1.0]])
F = torch.eye(2) * -2
R = torch.eye(2)
K, P_new = implicit_kf_cov_update(H, F, P, R)
print("2-D update:")
print("K:", K)
print("P_new:", P_new)

# # Finally, 3-D update
# # Same state and noise, but multiple observation
# H = torch.tensor([[0, 1.0], [0, 1.0], [0, 1.0]])
# F = torch.eye(3) * -1
# R = torch.eye(3)
# K, P_new = implicit_kf_cov_update(H, F, P, R)
# print("3-D update:")
# print("K:", K)
# print("P_new:", P_new)

